"""Rede local P2P real: manifestos por blocos, servidor de pares e download direto.

O coordenador continua sendo apenas o ponto de descoberta e reputação: os
blocos dos artefatos trafegam diretamente entre os nós pela rede local.
Cada artefato é dividido em blocos de tamanho fixo, cada bloco tem seu
próprio SHA-256 e o arquivo remontado é conferido contra o SHA-256 completo
antes de entrar no ``ContentStore``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

import httpx

from enxame.node_agent.content_store import (
    ArtifactNotFoundError,
    ContentStore,
    ContentStoreError,
    HashMismatchError,
    InvalidHashError,
    normalize_hash,
)

logger = logging.getLogger("enxame.node_agent.p2p")

P2P_PROTOCOL_VERSION = 1
DEFAULT_BLOCK_SIZE = 256 * 1024
_HASH_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")


class P2PError(ContentStoreError):
    """Falha genérica de descoberta ou transferência P2P."""


class ManifestError(P2PError, ValueError):
    """Manifesto de artefato inválido."""


class PeerUnavailableError(P2PError):
    """Peer não respondeu ou respondeu com erro."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_peer_url(url: str) -> str:
    value = str(url or "").strip().rstrip("/")
    if not value.lower().startswith(("http://", "https://")):
        raise P2PError(f"URL de peer inválida: {url!r}")
    return value


def _normalize_block_hash(value: str) -> str:
    if not isinstance(value, str) or not _HASH_RE.match(value.strip()):
        raise ManifestError(f"hash de bloco inválido: {value!r}")
    return normalize_hash(value)


def manifest_cache_dir(store: ContentStore) -> Path:
    path = store.root / "manifests"
    path.mkdir(parents=True, exist_ok=True)
    return path


def manifest_cache_path(store: ContentStore, digest: str, block_size: int) -> Path:
    hex_digest = normalize_hash(digest).split(":", 1)[1]
    return manifest_cache_dir(store) / f"{hex_digest}-{int(block_size)}.json"


def validate_manifest(manifest: Any, *, expected_hash: str | None = None) -> dict:
    if not isinstance(manifest, dict):
        raise ManifestError("manifesto deve ser um objeto JSON")
    try:
        digest = normalize_hash(str(manifest.get("hash") or ""))
    except InvalidHashError as error:
        raise ManifestError(str(error)) from error
    if expected_hash is not None and digest != normalize_hash(expected_hash):
        raise ManifestError(
            f"manifesto pertence a outro artefato: esperado {normalize_hash(expected_hash)}, "
            f"recebido {digest}"
        )
    try:
        size_bytes = int(manifest.get("size_bytes"))
        block_size = int(manifest.get("block_size"))
        block_count = int(manifest.get("block_count"))
    except (TypeError, ValueError) as error:
        raise ManifestError("tamanho/blocos do manifesto inválidos") from error
    if size_bytes < 0:
        raise ManifestError("size_bytes não pode ser negativo")
    if block_size <= 0:
        raise ManifestError("block_size deve ser maior que zero")
    raw_blocks = manifest.get("blocks")
    if not isinstance(raw_blocks, list):
        raise ManifestError("manifesto precisa listar 'blocks'")
    if len(raw_blocks) != block_count:
        raise ManifestError("block_count divergente da lista de blocos")
    expected_count = (size_bytes + block_size - 1) // block_size if size_bytes else 0
    if block_count != expected_count:
        raise ManifestError(
            f"quantidade de blocos inválida: esperado {expected_count}, recebido {block_count}"
        )
    blocks: list[dict] = []
    total = 0
    for index, raw in enumerate(raw_blocks):
        if not isinstance(raw, dict):
            raise ManifestError("cada bloco deve ser um objeto JSON")
        if int(raw.get("index", -1)) != index:
            raise ManifestError(f"índice de bloco fora de ordem no bloco {index}")
        try:
            block_hash = _normalize_block_hash(str(raw.get("hash") or ""))
            block_len = int(raw.get("size_bytes"))
        except (TypeError, ValueError) as error:
            raise ManifestError(f"bloco {index} inválido") from error
        if block_len <= 0 or block_len > block_size:
            raise ManifestError(f"tamanho inválido no bloco {index}")
        if index < block_count - 1 and block_len != block_size:
            raise ManifestError(f"bloco {index} deveria ter {block_size} bytes")
        total += block_len
        blocks.append({"index": index, "hash": block_hash, "size_bytes": block_len})
    if total != size_bytes:
        raise ManifestError(
            f"soma dos blocos ({total}) difere de size_bytes ({size_bytes})"
        )
    normalized = {
        "manifest_version": 1,
        "hash": digest,
        "algorithm": "sha256",
        "size_bytes": size_bytes,
        "block_size": block_size,
        "block_count": block_count,
        "blocks": blocks,
    }
    for optional in ("filename", "kind", "license", "source"):
        value = manifest.get(optional)
        if value is not None:
            normalized[optional] = str(value)
    return normalized


def build_manifest(
    store: ContentStore,
    digest: str,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict:
    """Calcula (ou reaproveita do cache) o manifesto de blocos do artefato."""
    normalized = normalize_hash(digest)
    if int(block_size) <= 0:
        raise ManifestError("block_size deve ser maior que zero")
    block_size = int(block_size)
    try:
        record = store.get(normalized)
    except ContentStoreError as error:
        raise P2PError(str(error)) from error
    path = Path(record["path"])
    if not path.is_file():
        raise P2PError(f"objeto ausente no disco: {normalized}")
    blocks: list[dict] = []
    full_hasher = hashlib.sha256()
    size = 0
    index = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(block_size)
            if not chunk:
                break
            full_hasher.update(chunk)
            blocks.append(
                {
                    "index": index,
                    "hash": "sha256:" + hashlib.sha256(chunk).hexdigest(),
                    "size_bytes": len(chunk),
                }
            )
            size += len(chunk)
            index += 1
    actual = "sha256:" + full_hasher.hexdigest()
    if actual != normalized:
        raise HashMismatchError(
            f"artefato local corrompido: esperado {normalized}, obtido {actual}",
            expected_hash=normalized,
            actual_hash=actual,
        )
    manifest = {
        "manifest_version": 1,
        "hash": normalized,
        "algorithm": "sha256",
        "size_bytes": size,
        "block_size": block_size,
        "block_count": len(blocks),
        "blocks": blocks,
    }
    for optional in ("filename", "kind", "license", "source"):
        if record.get(optional) is not None:
            manifest[optional] = record[optional]
    manifest = validate_manifest(manifest)
    save_manifest(store, manifest)
    return manifest


def save_manifest(store: ContentStore, manifest: dict) -> dict:
    normalized = validate_manifest(manifest)
    path = manifest_cache_path(store, normalized["hash"], normalized["block_size"])
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return normalized


def load_cached_manifest(
    store: ContentStore, digest: str, block_size: int | None = None
) -> dict | None:
    normalized = normalize_hash(digest)
    path = (
        manifest_cache_path(store, normalized, int(block_size))
        if block_size is not None
        else None
    )
    candidates: list[Path]
    if path is not None:
        candidates = [path] if path.is_file() else []
    else:
        hex_digest = normalized.split(":", 1)[1]
        candidates = sorted(manifest_cache_dir(store).glob(f"{hex_digest}-*.json"))
    for candidate in candidates:
        try:
            manifest = validate_manifest(
                json.loads(candidate.read_text(encoding="utf-8")),
                expected_hash=normalized,
            )
        except (OSError, json.JSONDecodeError, ManifestError):
            continue
        if block_size is None or manifest["block_size"] == int(block_size):
            return manifest
    return None


def manifest_for_store(
    store: ContentStore,
    digest: str,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    use_cache: bool = True,
) -> dict:
    if use_cache:
        cached = load_cached_manifest(store, digest, block_size)
        if cached is not None:
            return cached
    return build_manifest(store, digest, block_size=block_size)


def _block_bytes(
    store: ContentStore, manifest: dict, index: int, *, max_block_size: int
) -> tuple[bytes, str]:
    blocks = manifest.get("blocks") or []
    if index < 0 or index >= len(blocks):
        raise P2PError(f"bloco inexistente: {index}")
    block = blocks[index]
    size = int(block["size_bytes"])
    if size > max_block_size:
        raise P2PError("bloco excede o limite permitido")
    path = store.object_path(manifest["hash"])
    if not path.is_file():
        raise P2PError(f"artefato não existe no cache local: {manifest['hash']}")
    offset = index * int(manifest["block_size"])
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(size)
    if len(data) != size:
        raise P2PError(f"leitura curta no bloco {index}")
    actual = "sha256:" + hashlib.sha256(data).hexdigest()
    if actual != block["hash"]:
        raise HashMismatchError(
            f"bloco {index} corrompido no cache local",
            expected_hash=block["hash"],
            actual_hash=actual,
        )
    return data, actual


class _PeerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    owner: "PeerServer"


class _PeerHandler(BaseHTTPRequestHandler):
    server_version = "EnxamePeer/0.1"

    @property
    def owner(self) -> "PeerServer":
        return self.server.owner  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Enxame-Peer-Protocol", str(P2P_PROTOCOL_VERSION))
        self.send_header("X-Enxame-Node-Id", str(self.owner.node_id))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, data: Any) -> None:
        self._send(
            status,
            json.dumps(data, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _send_error(self, status: int, detail: str) -> None:
        self._send_json(status, {"detail": detail})

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("HEAD")

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def _handle(self, method: str) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        owner = self.owner
        try:
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "enxame-node-peer",
                        "node_id": owner.node_id,
                        "protocol_version": P2P_PROTOCOL_VERSION,
                    },
                )
                return
            if path == "/v1/peer/info":
                stats = owner.stats()
                self._send_json(
                    200,
                    {
                        "node_id": owner.node_id,
                        "protocol_version": P2P_PROTOCOL_VERSION,
                        "block_size": owner.block_size,
                        "objects": owner.store.stats()["objects"],
                        "stats": stats,
                    },
                )
                return
            if path == "/v1/peer/stats":
                self._send_json(200, owner.stats())
                return
            if path.startswith("/v1/peer/manifests/"):
                raw_hash = unquote(path[len("/v1/peer/manifests/"):]).strip("/")
                if "/" in raw_hash:
                    raise P2PError("hash inválido")
                digest = normalize_hash(raw_hash)
                block_size: int | None = None
                if query.get("block_size"):
                    try:
                        block_size = int(query["block_size"][0])
                    except ValueError as error:
                        raise P2PError("block_size inválido") from error
                manifest = load_cached_manifest(owner.store, digest, block_size)
                if manifest is None:
                    if block_size is not None:
                        manifest = build_manifest(
                            owner.store, digest, block_size=block_size
                        )
                    else:
                        manifest = manifest_for_store(owner.store, digest)
                owner.record_manifest_request(digest)
                self._send_json(200, manifest)
                return
            if path.startswith("/v1/peer/blocks/"):
                rest = path[len("/v1/peer/blocks/"):].strip("/")
                parts = rest.split("/")
                if len(parts) != 2:
                    raise P2PError("rota de bloco inválida")
                digest = normalize_hash(unquote(parts[0]))
                try:
                    index = int(parts[1])
                except ValueError as error:
                    raise P2PError("índice de bloco inválido") from error
                if not owner.store.exists(digest):
                    raise P2PError(f"artefato não encontrado: {digest}")
                manifest = load_cached_manifest(owner.store, digest)
                if manifest is None:
                    manifest = manifest_for_store(owner.store, digest)
                data, block_hash = _block_bytes(
                    owner.store,
                    manifest,
                    index,
                    max_block_size=owner.max_block_size,
                )
                owner.record_block_served(digest, index, len(data))
                self._send(
                    200,
                    data,
                    "application/octet-stream",
                    extra_headers={
                        "X-Enxame-Artifact-Hash": digest,
                        "X-Enxame-Block-Hash": block_hash,
                        "X-Enxame-Block-Index": str(index),
                        "X-Enxame-Block-Size": str(len(data)),
                    },
                )
                return
            if method == "HEAD":
                raise P2PError("rota não encontrada")
            raise P2PError("rota não encontrada")
        except InvalidHashError as error:
            self._send_error(400, str(error))
        except HashMismatchError as error:
            self._send_error(409, str(error))
        except (P2PError, ArtifactNotFoundError) as error:
            status = 404 if isinstance(error, ArtifactNotFoundError) else 400
            text = str(error)
            if "não encontrado" in text or "não existe" in text:
                status = 404
            self._send_error(status, text)
        except Exception as error:  # nunca derrubar o servidor de pares
            logger.exception("Erro no servidor de pares: %s", error)
            self._send_error(500, f"erro interno no peer: {error}")


class PeerServer:
    """Servidor HTTP somente leitura que oferece blocos do ContentStore local."""

    def __init__(
        self,
        storage_path: str | Path,
        node_id: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> None:
        self.store = ContentStore(storage_path)
        self.node_id = str(node_id)
        self.host = str(host or "127.0.0.1")
        self.port = int(port)
        self.block_size = int(block_size)
        self.max_block_size = max(self.block_size * 4, 4 * 1024 * 1024)
        self._stats_lock = threading.Lock()
        self._blocks_served = 0
        self._bytes_served = 0
        self._manifests_served = 0
        self._artifacts_served: set[str] = set()
        self.httpd = _PeerHTTPServer((self.host, self.port), _PeerHandler)
        self.httpd.owner = self
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host = self.host
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        port = self.httpd.server_address[1]
        return f"http://{host}:{port}"

    def record_manifest_request(self, digest: str) -> None:
        with self._stats_lock:
            self._manifests_served += 1

    def record_block_served(self, digest: str, index: int, size: int) -> None:
        with self._stats_lock:
            self._blocks_served += 1
            self._bytes_served += int(size)
            self._artifacts_served.add(str(digest))

    def stats(self) -> dict:
        with self._stats_lock:
            return {
                "node_id": self.node_id,
                "blocks_served": self._blocks_served,
                "bytes_served": self._bytes_served,
                "manifests_served": self._manifests_served,
                "artifacts_served": sorted(self._artifacts_served),
            }

    def start(self) -> "PeerServer":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name="enxame-peer-server",
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


def _parse_manifest_response(response: httpx.Response, expected: str) -> dict:
    try:
        payload = response.json()
    except ValueError as error:
        raise ManifestError("resposta de manifesto não é JSON") from error
    return validate_manifest(payload, expected_hash=expected)


def _fetch_manifest_from_peer(
    client: httpx.Client,
    peer_url: str,
    digest: str,
    *,
    block_size: int | None,
) -> tuple[dict, str | None]:
    url = f"{peer_url}/v1/peer/manifests/{quote(digest, safe='')}"
    if block_size is not None:
        url += f"?block_size={int(block_size)}"
    response = client.get(url)
    if response.status_code != 200:
        raise PeerUnavailableError(
            f"peer {peer_url} respondeu HTTP {response.status_code} no manifesto"
        )
    manifest = _parse_manifest_response(response, digest)
    return manifest, response.headers.get("X-Enxame-Node-Id")


def _fetch_block_from_peer(
    client: httpx.Client,
    peer_url: str,
    digest: str,
    index: int,
    expected_size: int,
) -> tuple[bytes, str | None]:
    url = (
        f"{peer_url}/v1/peer/blocks/{quote(digest, safe='')}/{int(index)}"
    )
    with client.stream("GET", url) as response:
        if response.status_code != 200:
            raise PeerUnavailableError(
                f"peer {peer_url} respondeu HTTP {response.status_code} no bloco {index}"
            )
        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            if not chunk:
                continue
            size += len(chunk)
            if size > expected_size:
                raise PeerUnavailableError(
                    f"peer {peer_url} enviou bloco {index} maior que o manifesto"
                )
            chunks.append(chunk)
        node_id = response.headers.get("X-Enxame-Node-Id")
    return b"".join(chunks), node_id


def download_from_peers(
    store: ContentStore,
    expected_hash: str,
    peer_urls: list[str],
    *,
    block_size: int | None = None,
    timeout: float = 30.0,
    force: bool = False,
    pin: bool = False,
    license: str | None = None,
    source: str | None = None,
    kind: str | None = None,
    filename: str | None = None,
    metadata: dict[str, Any] | None = None,
    max_bytes: int | None = None,
) -> dict:
    """Baixa um artefato por blocos diretamente dos peers e valida tudo."""
    started = time.monotonic()
    expected = normalize_hash(expected_hash)
    peers = list(dict.fromkeys(normalize_peer_url(url) for url in (peer_urls or [])))
    if not peers:
        raise P2PError("nenhum peer disponível para transferência P2P")
    timeout_value = float(timeout)
    if timeout_value <= 0:
        raise P2PError("timeout deve ser maior que zero")

    if not force:
        with store._lock:
            cached = store._cached_valid(expected)
            if cached is not None:
                record = store._apply_metadata(
                    expected,
                    cached["size_bytes"],
                    license=license,
                    source=source,
                    kind=kind,
                    filename=filename,
                    metadata=metadata,
                )
                if pin:
                    record["pinned"] = True
                    store._write_sidecar(expected, record)
                    pinned = store._load_record(expected)
                    if pinned is not None:
                        record = pinned
                result = store._with_path(record)
                result["cache_hit"] = True
                result["p2p"] = {
                    "cache_hit": True,
                    "blocks_total": 0,
                    "blocks_downloaded": 0,
                    "bytes": 0,
                    "source_peer_url": None,
                    "source_peer": None,
                    "manifest_peer_url": None,
                    "manifest_peer_node_id": None,
                    "blocks_from": {},
                    "duration_ms": round((time.monotonic() - started) * 1000, 2),
                    "candidates": len(peers),
                }
                cached_manifest = load_cached_manifest(store, expected)
                if cached_manifest is not None:
                    result["p2p"]["block_size"] = cached_manifest["block_size"]
                return result

    manifest: dict | None = None
    manifest_peer_url: str | None = None
    manifest_peer_node_id: str | None = None
    manifest_errors: dict[str, str] = {}
    with httpx.Client(timeout=timeout_value, follow_redirects=True) as client:
        for peer in peers:
            try:
                candidate, node_id = _fetch_manifest_from_peer(
                    client, peer, expected, block_size=block_size
                )
            except (httpx.HTTPError, P2PError, ManifestError) as error:
                manifest_errors[peer] = str(error)
                continue
            if max_bytes is not None and candidate["size_bytes"] > int(max_bytes):
                raise P2PError(
                    f"artefato excede o limite de {max_bytes} bytes: {candidate['size_bytes']}"
                )
            manifest = candidate
            manifest_peer_url = peer
            manifest_peer_node_id = node_id
            break
        if manifest is None:
            raise P2PError(
                "nenhum peer forneceu manifesto válido para "
                f"{expected}: {json.dumps(manifest_errors, ensure_ascii=False)}"
            )

        ordered_peers = [manifest_peer_url] + [p for p in peers if p != manifest_peer_url]
        peer_node_ids: dict[str, str | None] = {manifest_peer_url: manifest_peer_node_id}
        blocks_from: dict[str, int] = {}
        bytes_from: dict[str, int] = {}
        failed_attempts: list[dict] = []
        source_peer_url: str | None = None
        source_peer_node_id: str | None = None
        temp = store._new_temp_path()
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            with temp.open("wb") as output:
                for block in manifest["blocks"]:
                    index = int(block["index"])
                    expected_block_hash = block["hash"]
                    expected_size = int(block["size_bytes"])
                    data: bytes | None = None
                    served_by: str | None = None
                    served_by_node: str | None = None
                    for peer in ordered_peers:
                        try:
                            candidate_bytes, node_id = _fetch_block_from_peer(
                                client,
                                peer,
                                expected,
                                index,
                                expected_size,
                            )
                        except (httpx.HTTPError, P2PError) as error:
                            failed_attempts.append(
                                {"peer": peer, "block": index, "error": str(error)}
                            )
                            continue
                        actual_block_hash = (
                            "sha256:" + hashlib.sha256(candidate_bytes).hexdigest()
                        )
                        if len(candidate_bytes) != expected_size:
                            failed_attempts.append(
                                {
                                    "peer": peer,
                                    "block": index,
                                    "error": (
                                        f"tamanho divergente: esperado {expected_size}, "
                                        f"recebido {len(candidate_bytes)}"
                                    ),
                                }
                            )
                            continue
                        if actual_block_hash != expected_block_hash:
                            failed_attempts.append(
                                {
                                    "peer": peer,
                                    "block": index,
                                    "error": (
                                        f"hash divergente: esperado {expected_block_hash}, "
                                        f"recebido {actual_block_hash}"
                                    ),
                                }
                            )
                            continue
                        data = candidate_bytes
                        served_by = peer
                        served_by_node = node_id
                        if node_id:
                            peer_node_ids[peer] = node_id
                        break
                    if data is None or served_by is None:
                        raise P2PError(
                            f"bloco {index} indisponível em todos os peers "
                            f"({len(ordered_peers)} tentados)"
                        )
                    output.write(data)
                    hasher.update(data)
                    total_bytes += len(data)
                    blocks_from[served_by] = blocks_from.get(served_by, 0) + 1
                    bytes_from[served_by] = bytes_from.get(served_by, 0) + len(data)
                    if source_peer_url is None:
                        source_peer_url = served_by
                        source_peer_node_id = served_by_node
                output.flush()
                os.fsync(output.fileno())
            actual = "sha256:" + hasher.hexdigest()
            if actual != expected:
                raise HashMismatchError(
                    f"hash divergente após remontagem P2P: esperado {expected}, obtido {actual}",
                    expected_hash=expected,
                    actual_hash=actual,
                )
            full_manifest = validate_manifest(manifest, expected_hash=expected)
            with store._lock:
                target = store.object_path(expected)
                target.parent.mkdir(parents=True, exist_ok=True)
                existed = target.exists()
                os.replace(temp, target)
                effective_filename = (
                    filename
                    or full_manifest.get("filename")
                )
                effective_metadata = dict(metadata or {})
                record = store._apply_metadata(
                    expected,
                    total_bytes,
                    license=license or full_manifest.get("license"),
                    source=source or f"p2p:{source_peer_url}",
                    kind=kind or full_manifest.get("kind"),
                    filename=effective_filename,
                    metadata=effective_metadata,
                )
                if pin:
                    record["pinned"] = True
                    record["last_accessed_at"] = _now_iso()
                    store._write_sidecar(expected, record)
                save_manifest(store, full_manifest)
                result = store._with_path(record)
        except Exception:
            temp.unlink(missing_ok=True)
            raise

    result["cache_hit"] = False
    result["deduplicated"] = existed
    result["p2p"] = {
        "cache_hit": False,
        "block_size": int(manifest["block_size"]),
        "manifest_peer_url": manifest_peer_url,
        "manifest_peer_node_id": manifest_peer_node_id,
        "source_peer_url": source_peer_url,
        "source_peer": source_peer_node_id,
        "blocks_total": int(manifest["block_count"]),
        "blocks_downloaded": int(manifest["block_count"]),
        "bytes": total_bytes,
        "blocks_from": blocks_from,
        "bytes_from": bytes_from,
        "peer_nodes": {k: v for k, v in peer_node_ids.items() if v},
        "candidates": len(ordered_peers),
        "failed_attempts": failed_attempts[:50],
        "failed_attempt_count": len(failed_attempts),
        "duration_ms": round((time.monotonic() - started) * 1000, 2),
    }
    return result


def announce_artifact(
    coordinator_url: str,
    node_id: str,
    store: ContentStore,
    digest: str,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    timeout: float = 10.0,
) -> dict:
    manifest = manifest_for_store(store, digest, block_size=block_size)
    payload = {
        "node_id": node_id,
        "hash": manifest["hash"],
        "size_bytes": manifest["size_bytes"],
        "block_size": manifest["block_size"],
        "blocks": manifest["blocks"],
        "filename": manifest.get("filename"),
        "kind": manifest.get("kind"),
        "license": manifest.get("license"),
        "source": manifest.get("source"),
    }
    with httpx.Client(timeout=timeout) as client:
        response = client.post(f"{coordinator_url.rstrip('/')}/v1/p2p/artifacts", json=payload)
        response.raise_for_status()
        return response.json()


def announce_local_artifacts(
    coordinator_url: str,
    node_id: str,
    storage_path: str | Path,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    timeout: float = 10.0,
) -> dict:
    store = ContentStore(storage_path)
    announced: list[str] = []
    errors: list[dict] = []
    for record in store.list():
        digest = record["hash"]
        try:
            announce_artifact(
                coordinator_url,
                node_id,
                store,
                digest,
                block_size=block_size,
                timeout=timeout,
            )
            announced.append(digest)
        except (httpx.HTTPError, ContentStoreError, OSError) as error:
            errors.append({"hash": digest, "error": str(error)})
    return {"announced": announced, "count": len(announced), "errors": errors}


def peer_urls_from_config(config: dict, *, actual_port: int | None = None) -> str | None:
    """Resolve a URL anunciada do peer a partir da configuração do nó."""
    explicit = str(config.get("p2p_advertise_url") or "").strip().rstrip("/")
    if explicit:
        return explicit
    bind_host = str(config.get("p2p_bind_host") or "127.0.0.1").strip()
    port = actual_port if actual_port is not None else config.get("p2p_port")
    if port is None:
        return None
    if bind_host in ("0.0.0.0", "::", ""):
        # Sem URL explícita, usa o IP local da máquina na rede.
        try:
            import socket

            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect(("192.168.1.1", 9))
                bind_host = probe.getsockname()[0]
            finally:
                probe.close()
        except OSError:
            bind_host = "127.0.0.1"
    return f"http://{bind_host}:{int(port)}"

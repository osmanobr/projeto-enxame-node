"""Cache local de artefatos endereçados por SHA-256 (ContentStore).

Cada artefato é guardado pelo seu hash no formato ``sha256:<64 hex>``,
com metadados em um arquivo lateral JSON. Escritas de objeto e de
metadados são atômicas (arquivo temporário + ``os.replace``) para evitar
arquivos parciais após queda de energia ou encerramento abrupto.

O armazenamento é local e substituível: a transferência P2P por blocos
(M4-02/M4-06) reutilizará a mesma interface de verificação e pinagem.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

_HASH_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_DEFAULT_CHUNK_SIZE = 1024 * 1024
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()

TRANSIENT_FIELDS = ("path", "cache_hit", "deduplicated")


class ContentStoreError(Exception):
    """Erro base do ContentStore."""


class InvalidHashError(ContentStoreError, ValueError):
    """Hash SHA-256 informado não está no formato aceito."""


class ArtifactNotFoundError(ContentStoreError):
    """Artefato não existe no cache local."""


class ArtifactPinnedError(ContentStoreError):
    """Artefato fixado (pin) não pode ser removido sem ``force=True``."""


class HashMismatchError(ContentStoreError):
    """Conteúdo baixado ou em repouso não corresponde ao hash esperado."""

    def __init__(self, message: str, *, expected_hash: str, actual_hash: str) -> None:
        super().__init__(message)
        self.expected_hash = expected_hash
        self.actual_hash = actual_hash


class FetchError(ContentStoreError):
    """Falha de rede ou HTTP durante o download de um artefato."""


class SizeLimitError(ContentStoreError):
    """Download excedeu o limite máximo configurado."""


def _root_lock(root: Path) -> threading.RLock:
    key = os.path.normcase(str(root))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_hash(value: str) -> str:
    """Aceita ``<64 hex>`` ou ``sha256:<64 hex>`` e devolve a forma canônica."""
    if not isinstance(value, str):
        raise InvalidHashError(f"hash SHA-256 inválido: {value!r}")
    match = _HASH_RE.match(value.strip())
    if not match:
        raise InvalidHashError(f"hash SHA-256 inválido: {value!r}")
    return "sha256:" + match.group(1).lower()


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _hash_file(path: Path, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return "sha256:" + hasher.hexdigest(), size


class ContentStore:
    """Armazenamento local endereçado por conteúdo."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.objects_dir = self.root / "objects" / "sha256"
        self.metadata_dir = self.root / "metadata" / "sha256"
        self.tmp_dir = self.root / "tmp"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self._lock = _root_lock(self.root)

    # ------------------------------------------------------------------
    # Caminhos internos
    # ------------------------------------------------------------------
    def _digest_hex(self, digest: str) -> str:
        return normalize_hash(digest).split(":", 1)[1]

    def object_path(self, digest: str) -> Path:
        hex_digest = self._digest_hex(digest)
        return self.objects_dir / hex_digest[:2] / hex_digest

    def metadata_path(self, digest: str) -> Path:
        hex_digest = self._digest_hex(digest)
        return self.metadata_dir / hex_digest[:2] / f"{hex_digest}.json"

    def _new_temp_path(self) -> Path:
        return self.tmp_dir / f"{uuid.uuid4().hex}.tmp"

    # ------------------------------------------------------------------
    # Metadados
    # ------------------------------------------------------------------
    def _read_sidecar(self, digest: str) -> dict | None:
        path = self.metadata_path(digest)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        return data

    def _write_sidecar(self, digest: str, record: dict) -> None:
        path = self.metadata_path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        persisted = {
            key: value for key, value in record.items() if key not in TRANSIENT_FIELDS
        }
        payload = json.dumps(persisted, ensure_ascii=False, indent=2) + "\n"
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink(missing_ok=True)

    def _default_record(self, digest: str, size_bytes: int = 0) -> dict:
        now = _now_iso()
        return {
            "hash": normalize_hash(digest),
            "algorithm": "sha256",
            "size_bytes": int(size_bytes),
            "created_at": now,
            "updated_at": now,
            "last_accessed_at": now,
            "last_verified_at": None,
            "pinned": False,
            "license": None,
            "source": None,
            "kind": None,
            "filename": None,
            "metadata": {},
        }

    def _load_record(self, digest: str, *, create_if_missing: bool = False) -> dict | None:
        normalized = normalize_hash(digest)
        object_path = self.object_path(normalized)
        record = self._read_sidecar(normalized)
        if record is None:
            if not object_path.exists():
                return None
            stat = object_path.stat()
            created = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
            record = self._default_record(normalized, stat.st_size)
            record["created_at"] = created
            record["updated_at"] = created
            record["last_accessed_at"] = created
            if create_if_missing:
                self._write_sidecar(normalized, record)
        record["hash"] = normalized
        record.setdefault("size_bytes", object_path.stat().st_size if object_path.exists() else 0)
        record.setdefault("pinned", False)
        record.setdefault("metadata", {})
        return record

    def _apply_metadata(
        self,
        digest: str,
        size_bytes: int,
        *,
        license: str | None = None,
        source: str | None = None,
        kind: str | None = None,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
        touch: bool = True,
        preserve_access: bool = False,
    ) -> dict:
        normalized = normalize_hash(digest)
        now = _now_iso()
        record = self._read_sidecar(normalized) or self._default_record(normalized)
        if not record.get("created_at"):
            record["created_at"] = now
        record["hash"] = normalized
        record["size_bytes"] = int(size_bytes)
        record["updated_at"] = now
        if touch and not preserve_access:
            record["last_accessed_at"] = now
        if license is not None:
            record["license"] = str(license)
        if source is not None:
            record["source"] = str(source)
        if kind is not None:
            record["kind"] = str(kind)
        if filename is not None:
            record["filename"] = str(filename)
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ContentStoreError("metadata deve ser um objeto JSON")
            try:
                json.dumps(metadata)
            except (TypeError, ValueError) as error:
                raise ContentStoreError(
                    f"metadata não é JSON serializável: {error}"
                ) from error
            merged = dict(record.get("metadata") or {})
            merged.update(metadata)
            record["metadata"] = merged
        self._write_sidecar(normalized, record)
        return record

    def _with_path(self, record: dict) -> dict:
        enriched = dict(record)
        enriched["path"] = str(self.object_path(record["hash"]))
        return enriched

    def _touch(self, record: dict) -> dict:
        now = _now_iso()
        record["last_accessed_at"] = now
        self._write_sidecar(record["hash"], record)
        return record

    # ------------------------------------------------------------------
    # Inserção local
    # ------------------------------------------------------------------
    def put_bytes(
        self,
        data: bytes,
        *,
        license: str | None = None,
        source: str | None = None,
        kind: str | None = None,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data deve ser bytes")
        raw = bytes(data)
        digest = sha256_bytes(raw)
        with self._lock:
            target = self.object_path(digest)
            existed = target.exists()
            temp = self._new_temp_path()
            try:
                with temp.open("wb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            record = self._apply_metadata(
                digest,
                len(raw),
                license=license,
                source=source,
                kind=kind,
                filename=filename,
                metadata=metadata,
            )
            result = self._with_path(record)
            result["deduplicated"] = existed
            return result

    def put_file(
        self,
        file_path: str | Path,
        *,
        license: str | None = None,
        source: str | None = None,
        kind: str | None = None,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
    ) -> dict:
        source_path = Path(file_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"arquivo não encontrado: {source_path}")
        hasher = hashlib.sha256()
        size = 0
        with self._lock:
            temp = self._new_temp_path()
            try:
                with source_path.open("rb") as reader, temp.open("wb") as writer:
                    while True:
                        chunk = reader.read(chunk_size)
                        if not chunk:
                            break
                        hasher.update(chunk)
                        writer.write(chunk)
                        size += len(chunk)
                    writer.flush()
                    os.fsync(writer.fileno())
                digest = "sha256:" + hasher.hexdigest()
                target = self.object_path(digest)
                existed = target.exists()
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            record = self._apply_metadata(
                digest,
                size,
                license=license,
                source=source or str(source_path),
                kind=kind,
                filename=filename or source_path.name,
                metadata=metadata,
            )
            result = self._with_path(record)
            result["deduplicated"] = existed
            return result

    # ------------------------------------------------------------------
    # Download HTTP com verificação
    # ------------------------------------------------------------------
    def fetch(
        self,
        url: str,
        *,
        expected_hash: str | None = None,
        license: str | None = None,
        source: str | None = None,
        kind: str | None = None,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
        timeout: float = 60.0,
        max_bytes: int | None = None,
        force: bool = False,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
    ) -> dict:
        expected: str | None = None
        if expected_hash is not None:
            expected = normalize_hash(expected_hash)
            if not force:
                with self._lock:
                    cached = self._cached_valid(expected)
                    if cached is not None:
                        record = self._apply_metadata(
                            expected,
                            cached["size_bytes"],
                            license=license,
                            source=source,
                            kind=kind,
                            filename=filename,
                            metadata=metadata,
                        )
                        result = self._with_path(record)
                        result["cache_hit"] = True
                        return result

        if not isinstance(url, str) or not url.strip():
            raise FetchError("url de download não informada")
        if url.lower().startswith(("http://", "https://")):
            pass
        else:
            raise FetchError(f"url de download deve começar com http:// ou https://: {url}")

        parsed_name = Path(urlparse(url).path).name or None
        effective_filename = filename or parsed_name
        effective_source = source or url
        temp = self._new_temp_path()
        hasher = hashlib.sha256()
        size = 0
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                with client.stream("GET", url) as response:
                    if response.status_code < 200 or response.status_code >= 300:
                        raise FetchError(
                            f"download falhou (HTTP {response.status_code}): {url}"
                        )
                    raw_length = response.headers.get("content-length")
                    declared_length: int | None = None
                    if raw_length and raw_length.isdigit():
                        declared_length = int(raw_length)
                    with temp.open("wb") as handle:
                        for chunk in response.iter_bytes(chunk_size=chunk_size):
                            if not chunk:
                                continue
                            size += len(chunk)
                            if max_bytes is not None and size > max_bytes:
                                raise SizeLimitError(
                                    f"download excedeu o limite de {max_bytes} bytes: {url}"
                                )
                            hasher.update(chunk)
                            handle.write(chunk)
                        handle.flush()
                        os.fsync(handle.fileno())
                    if declared_length is not None and size != declared_length:
                        raise FetchError(
                            f"download incompleto de {url}: recebidos {size} de {declared_length} bytes"
                        )
        except (FetchError, SizeLimitError):
            temp.unlink(missing_ok=True)
            raise
        except httpx.HTTPError as error:
            temp.unlink(missing_ok=True)
            raise FetchError(f"falha ao baixar {url}: {error}") from error
        except OSError as error:
            temp.unlink(missing_ok=True)
            raise ContentStoreError(f"falha ao gravar download temporário: {error}") from error

        actual = "sha256:" + hasher.hexdigest()
        if expected is not None and actual != expected:
            temp.unlink(missing_ok=True)
            raise HashMismatchError(
                f"hash divergente para {url}: esperado {expected}, obtido {actual}",
                expected_hash=expected,
                actual_hash=actual,
            )

        with self._lock:
            target = self.object_path(actual)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            record = self._apply_metadata(
                actual,
                size,
                license=license,
                source=effective_source,
                kind=kind,
                filename=effective_filename,
                metadata=metadata,
            )
            result = self._with_path(record)
            result["cache_hit"] = False
            return result

    def _cached_valid(self, digest: str) -> dict | None:
        path = self.object_path(digest)
        if not path.is_file():
            return None
        actual, size = _hash_file(path)
        if actual != digest:
            return None
        record = self._read_sidecar(digest) or self._default_record(digest, size)
        if int(record.get("size_bytes", size)) != size:
            return None
        record["size_bytes"] = size
        return record

    # ------------------------------------------------------------------
    # Consulta e conteúdo
    # ------------------------------------------------------------------
    def get(self, digest: str) -> dict:
        with self._lock:
            normalized = normalize_hash(digest)
            record = self._load_record(normalized)
            if record is None or not self.object_path(normalized).is_file():
                raise ArtifactNotFoundError(f"artefato não encontrado: {normalized}")
            return self._with_path(record)

    def exists(self, digest: str) -> bool:
        try:
            return self.object_path(digest).is_file()
        except InvalidHashError:
            return False

    def read_bytes(self, digest: str, *, verify: bool = True) -> bytes:
        with self._lock:
            normalized = normalize_hash(digest)
            path = self.object_path(normalized)
            if not path.is_file():
                raise ArtifactNotFoundError(f"artefato não encontrado: {normalized}")
            if verify:
                actual, _ = _hash_file(path)
                if actual != normalized:
                    raise HashMismatchError(
                        f"artefato corrompido no cache: esperado {normalized}, obtido {actual}",
                        expected_hash=normalized,
                        actual_hash=actual,
                    )
            record = self._load_record(normalized)
            if record is not None:
                self._touch(record)
            return path.read_bytes()

    def verify(self, digest: str) -> dict:
        with self._lock:
            normalized = normalize_hash(digest)
            path = self.object_path(normalized)
            if not path.is_file():
                return {
                    "hash": normalized,
                    "exists": False,
                    "valid": False,
                    "size_bytes": 0,
                    "expected_size_bytes": None,
                    "actual_hash": None,
                    "reason": "objeto não encontrado",
                }
            actual, size = _hash_file(path)
            record = self._read_sidecar(normalized)
            expected_size = record.get("size_bytes") if record else None
            reason: str | None = None
            if actual != normalized:
                reason = "hash divergente"
            elif expected_size is not None and int(expected_size) != size:
                reason = "tamanho divergente"
            valid = reason is None
            if valid and record is not None:
                record["last_verified_at"] = _now_iso()
                self._write_sidecar(normalized, record)
            return {
                "hash": normalized,
                "exists": True,
                "valid": valid,
                "size_bytes": size,
                "expected_size_bytes": expected_size,
                "actual_hash": actual,
                "reason": reason,
            }

    def verify_all(self) -> dict:
        with self._lock:
            objects = self.list()
            invalid: list[dict] = []
            valid_count = 0
            for record in objects:
                result = self.verify(record["hash"])
                if result["valid"]:
                    valid_count += 1
                else:
                    invalid.append(result)
            return {
                "checked": len(objects),
                "valid": valid_count,
                "invalid": len(invalid),
                "invalid_items": invalid,
            }

    def list(self) -> list[dict]:
        with self._lock:
            records: list[dict] = []
            if not self.objects_dir.exists():
                return records
            for path in sorted(self.objects_dir.glob("*/*")):
                if not path.is_file():
                    continue
                name = path.name
                if not _HASH_RE.match(name):
                    continue
                digest = "sha256:" + name.lower()
                record = self._load_record(digest)
                if record is None:
                    continue
                records.append(self._with_path(record))
            records.sort(key=lambda item: (item.get("created_at") or "", item["hash"]))
            return records

    def stats(self) -> dict:
        with self._lock:
            records = self.list()
            total_bytes = sum(int(item.get("size_bytes") or 0) for item in records)
            pinned = [item for item in records if item.get("pinned")]
            usage = shutil.disk_usage(self.root)
            return {
                "root": str(self.root),
                "objects": len(records),
                "total_bytes": total_bytes,
                "pinned_objects": len(pinned),
                "pinned_bytes": sum(int(item.get("size_bytes") or 0) for item in pinned),
                "free_bytes": usage.free,
                "disk_total_bytes": usage.total,
            }

    # ------------------------------------------------------------------
    # Pinagem, remoção e limpeza LRU
    # ------------------------------------------------------------------
    def pin(self, digest: str) -> dict:
        with self._lock:
            normalized = normalize_hash(digest)
            path = self.object_path(normalized)
            if not path.is_file():
                raise ArtifactNotFoundError(f"artefato não encontrado: {normalized}")
            record = self._load_record(normalized, create_if_missing=True)
            assert record is not None
            record["pinned"] = True
            record["last_accessed_at"] = _now_iso()
            self._write_sidecar(normalized, record)
            return self._with_path(record)

    def unpin(self, digest: str) -> dict:
        with self._lock:
            normalized = normalize_hash(digest)
            path = self.object_path(normalized)
            if not path.is_file():
                raise ArtifactNotFoundError(f"artefato não encontrado: {normalized}")
            record = self._load_record(normalized, create_if_missing=True)
            assert record is not None
            record["pinned"] = False
            self._write_sidecar(normalized, record)
            return self._with_path(record)

    def delete(self, digest: str, *, force: bool = False) -> dict:
        with self._lock:
            normalized = normalize_hash(digest)
            path = self.object_path(normalized)
            record = self._read_sidecar(normalized)
            if not path.is_file():
                raise ArtifactNotFoundError(f"artefato não encontrado: {normalized}")
            was_pinned = bool(record.get("pinned")) if record else False
            if was_pinned and not force:
                raise ArtifactPinnedError(
                    f"artefato fixado não pode ser removido sem force=True: {normalized}"
                )
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            sidecar = self.metadata_path(normalized)
            sidecar.unlink(missing_ok=True)
            return {
                "hash": normalized,
                "deleted": True,
                "freed_bytes": size,
                "was_pinned": was_pinned,
            }

    def prune(self, max_bytes: int, *, dry_run: bool = False) -> dict:
        try:
            limit = int(max_bytes)
        except (TypeError, ValueError) as error:
            raise ContentStoreError("max_bytes deve ser um número inteiro") from error
        if limit < 0:
            raise ContentStoreError("max_bytes não pode ser negativo")
        with self._lock:
            records = self.list()
            bytes_before = sum(int(item.get("size_bytes") or 0) for item in records)
            pinned_records = [item for item in records if item.get("pinned")]
            candidates = [item for item in records if not item.get("pinned")]
            candidates.sort(
                key=lambda item: (
                    item.get("last_accessed_at") or item.get("created_at") or "",
                    item["hash"],
                )
            )
            remaining = bytes_before
            planned: list[dict] = []
            for item in candidates:
                if remaining <= limit:
                    break
                planned.append(item)
                remaining -= int(item.get("size_bytes") or 0)

            removed: list[dict] = []
            freed_bytes = 0
            for item in planned:
                if not dry_run:
                    deleted = self.delete(item["hash"], force=True)
                    freed = int(deleted["freed_bytes"])
                else:
                    freed = int(item.get("size_bytes") or 0)
                freed_bytes += freed
                removed.append(
                    {
                        "hash": item["hash"],
                        "size_bytes": int(item.get("size_bytes") or 0),
                        "last_accessed_at": item.get("last_accessed_at"),
                        "kind": item.get("kind"),
                        "source": item.get("source"),
                    }
                )
            return {
                "max_bytes": limit,
                "dry_run": dry_run,
                "bytes_before": bytes_before,
                "freed_bytes": freed_bytes,
                "bytes_after": bytes_before - freed_bytes,
                "removed": removed,
                "removed_count": len(removed),
                "pinned_skipped": len(pinned_records),
                "target_met": (bytes_before - freed_bytes) <= limit,
            }

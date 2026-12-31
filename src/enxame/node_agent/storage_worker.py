"""Worker de tarefas ``storage`` do nó.

Executa operações no ContentStore local em um subprocesso isolado e grava
o resultado em JSON para o agente do nó devolver ao coordenador.

Uso:
    python -m enxame.node_agent.storage_worker \
        --storage-path ./storage --request req.json --result res.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any

from enxame.node_agent.content_store import (
    ContentStore,
    ContentStoreError,
    HashMismatchError,
    normalize_hash,
)
from enxame.node_agent.p2p import (
    DEFAULT_BLOCK_SIZE,
    P2PError,
    download_from_peers,
    manifest_for_store,
)

OPERATIONS = (
    "fetch",
    "fetch-p2p",
    "manifest",
    "verify",
    "pin",
    "unpin",
    "delete",
    "list",
    "stats",
    "prune",
)


class StorageOperationError(ContentStoreError):
    """Payload inválido ou operação de armazenamento desconhecida."""


def _require(payload: dict, key: str, operation: str) -> Any:
    value = payload.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise StorageOperationError(
            f"operação '{operation}' exige o campo '{key}'"
        )
    return value


def _optional_int(payload: dict, key: str, operation: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise StorageOperationError(
            f"campo '{key}' da operação '{operation}' deve ser inteiro"
        ) from error
    if parsed < 0:
        raise StorageOperationError(
            f"campo '{key}' da operação '{operation}' não pode ser negativo"
        )
    return parsed


def _hash_field(payload: dict, operation: str) -> str:
    value = payload.get("hash") or payload.get("expected_hash")
    if value is None:
        raise StorageOperationError(
            f"operação '{operation}' exige o campo 'hash'"
        )
    return normalize_hash(str(value))


def run_storage_operation(store: ContentStore, payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise StorageOperationError("payload da tarefa storage deve ser um objeto JSON")
    operation = str(payload.get("operation") or "").strip().lower()
    if operation not in OPERATIONS:
        available = ", ".join(OPERATIONS)
        raise StorageOperationError(
            f"operação de armazenamento desconhecida: {operation or '(vazia)'}; "
            f"use uma de: {available}"
        )

    if operation == "fetch":
        url = _require(payload, "url", operation)
        expected_hash = payload.get("expected_hash") or payload.get("hash")
        metadata = payload.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise StorageOperationError("campo 'metadata' deve ser um objeto JSON")
        timeout = payload.get("timeout", 60.0)
        try:
            timeout_value = float(timeout)
        except (TypeError, ValueError) as error:
            raise StorageOperationError("campo 'timeout' deve ser numérico") from error
        if timeout_value <= 0:
            raise StorageOperationError("campo 'timeout' deve ser maior que zero")
        record = store.fetch(
            str(url),
            expected_hash=str(expected_hash) if expected_hash else None,
            license=payload.get("license"),
            source=payload.get("source"),
            kind=payload.get("kind"),
            filename=payload.get("filename"),
            metadata=metadata,
            timeout=timeout_value,
            max_bytes=_optional_int(payload, "max_bytes", operation),
            force=bool(payload.get("force", False)),
        )
        if bool(payload.get("pin", False)):
            pinned = store.pin(record["hash"])
            record = {
                **pinned,
                "cache_hit": record.get("cache_hit"),
                "deduplicated": record.get("deduplicated"),
            }
        return record

    if operation == "fetch-p2p":
        expected_hash = payload.get("expected_hash") or payload.get("hash")
        if not expected_hash:
            raise StorageOperationError(
                "operação 'fetch-p2p' exige o campo 'hash' (ou 'expected_hash')"
            )
        peer_urls = payload.get("peer_urls")
        if not isinstance(peer_urls, list) or not peer_urls:
            raise StorageOperationError(
                "operação 'fetch-p2p' exige o campo 'peer_urls' com pelo menos um peer"
            )
        metadata = payload.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise StorageOperationError("campo 'metadata' deve ser um objeto JSON")
        timeout = payload.get("timeout", 60.0)
        try:
            timeout_value = float(timeout)
        except (TypeError, ValueError) as error:
            raise StorageOperationError("campo 'timeout' deve ser numérico") from error
        if timeout_value <= 0:
            raise StorageOperationError("campo 'timeout' deve ser maior que zero")
        block_size = _optional_int(payload, "block_size", operation)
        if block_size == 0:
            block_size = None
        try:
            record = download_from_peers(
                store,
                str(expected_hash),
                [str(url) for url in peer_urls],
                block_size=block_size,
                timeout=timeout_value,
                force=bool(payload.get("force", False)),
                pin=bool(payload.get("pin", False)),
                license=payload.get("license"),
                source=payload.get("source"),
                kind=payload.get("kind"),
                filename=payload.get("filename"),
                metadata=metadata,
                max_bytes=_optional_int(payload, "max_bytes", operation),
            )
            return record
        except (P2PError, HashMismatchError, ContentStoreError) as error:
            fallback_url = payload.get("fallback_url") or payload.get("url")
            allow_fallback = payload.get("allow_fallback", True)
            if not fallback_url or not allow_fallback or bool(payload.get("p2p_only")):
                raise
            record = store.fetch(
                str(fallback_url),
                expected_hash=str(expected_hash),
                license=payload.get("license"),
                source=payload.get("source"),
                kind=payload.get("kind"),
                filename=payload.get("filename"),
                metadata=metadata,
                timeout=timeout_value,
                max_bytes=_optional_int(payload, "max_bytes", operation),
                force=True,
            )
            if bool(payload.get("pin", False)):
                pinned = store.pin(record["hash"])
                record = {
                    **pinned,
                    "cache_hit": record.get("cache_hit"),
                    "deduplicated": record.get("deduplicated"),
                }
            record["p2p"] = {
                "cache_hit": False,
                "fallback": True,
                "error": str(error),
                "blocks_downloaded": 0,
                "bytes": 0,
            }
            return record

    if operation == "manifest":
        expected_hash = payload.get("hash") or payload.get("expected_hash")
        if not expected_hash:
            raise StorageOperationError(
                "operação 'manifest' exige o campo 'hash'"
            )
        block_size = _optional_int(payload, "block_size", operation) or DEFAULT_BLOCK_SIZE
        return manifest_for_store(
            store,
            normalize_hash(str(expected_hash)),
            block_size=block_size,
            use_cache=not bool(payload.get("force", False)),
        )

    if operation == "verify":
        expected_hash = payload.get("hash") or payload.get("expected_hash")
        if expected_hash:
            return store.verify(str(expected_hash))
        return store.verify_all()

    if operation == "pin":
        return store.pin(_hash_field(payload, operation))

    if operation == "unpin":
        return store.unpin(_hash_field(payload, operation))

    if operation == "delete":
        return store.delete(
            _hash_field(payload, operation),
            force=bool(payload.get("force", False)),
        )

    if operation == "list":
        records = store.list()
        kind = payload.get("kind")
        if kind is not None:
            records = [item for item in records if item.get("kind") == kind]
        return {"objects": records, "count": len(records)}

    if operation == "stats":
        return store.stats()

    if operation == "prune":
        max_bytes = payload.get("max_bytes")
        if max_bytes is None and payload.get("max_gb") is not None:
            try:
                max_bytes = int(float(payload["max_gb"]) * (1024**3))
            except (TypeError, ValueError) as error:
                raise StorageOperationError("campo 'max_gb' deve ser numérico") from error
        if max_bytes is None:
            raise StorageOperationError(
                "operação 'prune' exige o campo 'max_bytes' (ou 'max_gb')"
            )
        parsed = _optional_int({"max_bytes": max_bytes}, "max_bytes", operation)
        assert parsed is not None
        return store.prune(parsed, dry_run=bool(payload.get("dry_run", False)))

    raise StorageOperationError(f"operação não suportada: {operation}")


def execute_storage_task(storage_path: str | Path, payload: Any) -> dict:
    operation = (
        str(payload.get("operation") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    store = ContentStore(storage_path)
    result = run_storage_operation(store, payload)
    response: dict = {"operation": operation, "result": result}
    if operation in ("fetch", "fetch-p2p") and isinstance(result, dict):
        digest = result.get("hash")
        if digest:
            try:
                block_size = None
                p2p = result.get("p2p")
                if isinstance(p2p, dict):
                    block_size = p2p.get("block_size")
                if not block_size and isinstance(payload, dict):
                    block_size = payload.get("block_size")
                response["manifest"] = manifest_for_store(
                    store,
                    str(digest),
                    block_size=int(block_size) if block_size else DEFAULT_BLOCK_SIZE,
                )
            except (ContentStoreError, OSError, ValueError):
                pass
    return response


def write_json_atomic(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Worker storage do Enxame")
    parser.add_argument("--storage-path", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request_path = Path(args.request)
    payload: Any = None
    operation = ""
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            operation = str(payload.get("operation") or "").strip().lower()
        response = execute_storage_task(args.storage_path, payload)
        exit_code = 0
    except Exception as error:  # o worker sempre devolve JSON ao agente
        if not isinstance(error, ContentStoreError):
            traceback.print_exc()
        response = {
            "operation": operation,
            "error": {
                "type": type(error).__name__,
                "message": str(error),
            },
        }
        exit_code = 1
    try:
        write_json_atomic(args.result, response)
    except OSError as error:
        print(f"falha ao gravar resultado do worker storage: {error}", file=sys.stderr)
        return 2
    print(json.dumps(response, ensure_ascii=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

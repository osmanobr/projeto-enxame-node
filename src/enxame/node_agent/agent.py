import argparse
import hashlib
import json
import logging
import re
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import httpx
import psutil

from enxame.node_agent.content_store import normalize_hash
from enxame.node_agent.local_server import LocalNodeServer
from enxame.node_agent.p2p import (
    DEFAULT_BLOCK_SIZE,
    PeerServer,
    announce_local_artifacts,
    peer_urls_from_config,
)
from enxame.node_agent.runtime import DEFAULT_RUNTIME, NodeRuntime
from enxame.workspace_tools import normalize_allowed_roots

logger = logging.getLogger("enxame.node_agent")

_launched_jobs: set[str] = set()
_active_tasks: dict[str, dict] = {}
_worker_log_path: Path | None = None


def configure_logging(log_file: str | None = None) -> None:
    global _worker_log_path
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        _worker_log_path = path.with_name("workers.log")
    if sys.stdout is not None:
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(formatter)
        logger.addHandler(stream)
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())


def get_hardware() -> dict:
    gpu_count = 0
    gpu_type = None
    vram_gb = 0.0

    try:
        import torch

        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_type = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        pass

    storage = psutil.disk_usage("/")
    return {
        "cpu_cores": psutil.cpu_count(logical=True) or 1,
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "gpu_type": gpu_type,
        "gpu_count": gpu_count,
        "vram_gb": vram_gb,
        "storage_gb": round(storage.total / (1024**3), 2),
    }


def register(coordinator_url: str, config: dict) -> dict:
    hardware = get_hardware()
    node_id = config.get("node_id") or socket.gethostname()
    peer_url = (
        config.get("peer_url")
        or config.get("_resolved_peer_url")
        or config.get("p2p_advertise_url")
        or None
    )
    payload = {
        "node_id": node_id,
        "software_version": "0.1.0",
        "hardware": hardware,
        "network": config.get("network", {}),
        "roles": config.get("roles", ["training", "inference", "agent", "storage"]),
        "limits": config.get("limits", {}),
        "peer_url": peer_url,
    }

    with httpx.Client(timeout=10) as client:
        response = client.post(f"{coordinator_url}/v1/nodes", json=payload)
        response.raise_for_status()
        return response.json()


def register_with_retry(
    coordinator_url: str,
    config: dict,
    *,
    max_delay: float = 30.0,
    sleep=time.sleep,
    runtime: NodeRuntime | None = None,
) -> dict:
    rt = runtime or DEFAULT_RUNTIME
    delay = 1.0
    while True:
        try:
            node = register(coordinator_url, config)
            rt.mark_registered(node)
            return node
        except (httpx.HTTPError, OSError) as error:
            rt.mark_register_error(error)
            logger.warning(
                "Coordenador indisponível (%s); tentando novamente em %.0f s",
                error,
                delay,
            )
            sleep(delay)
            delay = min(max_delay, delay * 2)


def _latest_checkpoint(checkpoint_dir: Path) -> str:
    if not checkpoint_dir.exists():
        return ""
    checkpoints = sorted(
        checkpoint_dir.glob("epoch-*.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return str(checkpoints[0]) if checkpoints else ""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _download_resume_checkpoint(coordinator_url: str, task: dict) -> str | None:
    payload = task.get("payload") or {}
    reference = payload.get("resume_checkpoint")
    if not isinstance(reference, dict):
        return None
    raw_url = str(reference.get("download_url") or "").strip()
    if not raw_url:
        raise ValueError("checkpoint de retomada sem download_url")
    expected_hash = normalize_hash(str(reference.get("hash") or ""))
    if raw_url.startswith(("http://", "https://")):
        url = raw_url
    else:
        url = f"{coordinator_url.rstrip('/')}/{raw_url.lstrip('/')}"
    checkpoint_id = re.sub(
        r"[^A-Za-z0-9._-]", "_", str(reference.get("checkpoint_id") or "resume")
    )[:24] or "resume"
    try:
        epoch = int(reference.get("epoch", 0))
    except (TypeError, ValueError):
        epoch = 0
    checkpoint_dir = Path.cwd() / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / f"resume-{checkpoint_id}-epoch-{epoch}.pt"
    if target.is_file() and _file_sha256(target) == expected_hash:
        return str(target)
    temp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                if response.status_code != 200:
                    raise ValueError(
                        "download do checkpoint de retomada falhou "
                        f"(HTTP {response.status_code})"
                    )
                with temp.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
        actual_hash = _file_sha256(temp)
        if actual_hash != expected_hash:
            raise ValueError(
                "hash divergente no checkpoint de retomada: "
                f"esperado {expected_hash}, obtido {actual_hash}"
            )
        temp.replace(target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return str(target)


def _sync_training_dataset(
    coordinator_url: str,
    dataset_id: str,
    destination_db: str | Path | None = None,
) -> Path:
    """Baixa o dataset real do coordenador e persiste no SQLite local do nó."""
    dataset_id = str(dataset_id or "").strip()
    if not dataset_id:
        raise ValueError("tarefa training real exige dataset_artifact")
    url = (
        f"{coordinator_url.rstrip('/')}/v1/datasets/"
        f"{quote(dataset_id, safe='')}"
    )
    with httpx.Client(timeout=30) as client:
        response = client.get(url)
        if response.status_code != 200:
            raise ValueError(
                f"dataset {dataset_id} indisponível no coordenador "
                f"(HTTP {response.status_code})"
            )
        data = response.json()
    if not isinstance(data, dict):
        raise ValueError(f"resposta inválida do dataset {dataset_id}")
    text = str(data.get("text") or "")
    if not text.strip():
        raise ValueError(f"dataset {dataset_id} sem texto real no coordenador")

    target = (
        Path(destination_db)
        if destination_db is not None
        else Path.cwd() / "data" / "enxame.sqlite3"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT OR REPLACE INTO datasets(dataset_id,name,source,text,created_at) "
            "VALUES(?,?,?,?,?)",
            (
                str(data.get("dataset_id") or dataset_id),
                str(data.get("name") or dataset_id),
                str(data.get("source") or "coordenador"),
                text,
                str(data.get("created_at") or datetime.now(timezone.utc).isoformat()),
            ),
        )
        connection.commit()
    finally:
        connection.close()
    return target


def build_training_command(
    coordinator_url: str,
    node_id: str,
    *,
    job_id: str,
    model_artifact: str,
    dataset_artifact: str,
    epochs: int = 1,
    batch_size: int = 1,
    world_size: int = 1,
    rank: int = 0,
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
    seq_length: int = 32,
    validation_fraction: float = 0.1,
    seed: int = 42,
    synthetic: bool = False,
    resume_path: str | Path | None = None,
    dataset_db: str | Path | None = None,
) -> list[str]:
    command = [sys.executable, "-m", "torch.distributed.run"]
    if world_size == 1:
        command.append("--standalone")
    else:
        command.extend([
            f"--nnodes={world_size}",
            f"--node_rank={rank}",
            f"--master_addr={master_addr}",
            f"--master_port={master_port}",
        ])

    checkpoint_dir = Path.cwd() / "checkpoints"
    resolved_dataset_db = (
        Path(dataset_db)
        if dataset_db is not None
        else Path.cwd() / "data" / "enxame.sqlite3"
    )
    model = model_artifact if model_artifact.startswith("openai") else "openai-community/gpt2"
    command.extend([
        "--nproc_per_node=1",
        str(Path(__file__).resolve().parents[1] / "training" / "distributed_pilot.py"),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--dataset-db",
        str(resolved_dataset_db),
        "--dataset-id",
        dataset_artifact,
        "--model",
        model,
        "--job-id",
        job_id,
        "--node-id",
        node_id,
        "--coordinator-url",
        coordinator_url,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--seq-length",
        str(seq_length),
        "--validation-fraction",
        str(validation_fraction),
        "--seed",
        str(seed),
    ])
    if synthetic:
        command.append("--synthetic")
    if resume_path:
        command.extend(["--resume", str(resume_path)])
    return command


def resolve_storage_path(storage_path: str | Path | None) -> Path:
    path = Path(storage_path).expanduser() if storage_path else Path("storage")
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def resolve_agent_workspace_root(workspace_root: str | Path | None) -> Path:
    path = (
        Path(workspace_root).expanduser()
        if workspace_root
        else Path("agent_workspaces")
    )
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def build_storage_command(
    storage_path: str | Path,
    request_file: str | Path,
    result_file: str | Path,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "enxame.node_agent.storage_worker",
        "--storage-path",
        str(storage_path),
        "--request",
        str(request_file),
        "--result",
        str(result_file),
    ]


def _task_file_id(task_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(task_id or "task"))
    return safe[:120] or "task"


def _prepare_storage_files(
    task: dict, storage_path: str | Path | None
) -> tuple[Path, Path, Path]:
    storage_root = resolve_storage_path(storage_path)
    tasks_dir = storage_root / ".tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    file_id = _task_file_id(str(task.get("task_id") or "task"))
    request_file = tasks_dir / f"{file_id}.request.json"
    result_file = tasks_dir / f"{file_id}.result.json"
    payload = task.get("payload") or {}
    request_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result_file.unlink(missing_ok=True)
    return storage_root, request_file, result_file


def build_inference_command(
    request_file: str | Path, result_file: str | Path
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "enxame.node_agent.inference_worker",
        "--request",
        str(request_file),
        "--result",
        str(result_file),
    ]


def build_agent_command(
    workspace_root: str | Path,
    request_file: str | Path,
    result_file: str | Path,
    allowed_roots: list[str | Path] | str | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "enxame.node_agent.agent_worker",
        "--workspace-root",
        str(workspace_root),
    ]
    for allowed_root in normalize_allowed_roots(allowed_roots):
        command.extend(["--allowed-root", allowed_root])
    command.extend(
        [
            "--request",
            str(request_file),
            "--result",
            str(result_file),
        ]
    )
    return command


def _prepare_worker_files(
    task: dict, root: str | Path
) -> tuple[Path, Path, Path]:
    base = resolve_storage_path(root)
    tasks_dir = base / ".tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    file_id = _task_file_id(str(task.get("task_id") or "task"))
    request_file = tasks_dir / f"{file_id}.request.json"
    result_file = tasks_dir / f"{file_id}.result.json"
    payload = task.get("payload") or {}
    request_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result_file.unlink(missing_ok=True)
    return base, request_file, result_file


def build_task_command(
    task: dict,
    coordinator_url: str,
    node_id: str,
    *,
    storage_path: str | Path | None = None,
    workspace_root: str | Path | None = None,
    allowed_roots: list[str | Path] | str | None = None,
    request_file: str | Path | None = None,
    result_file: str | Path | None = None,
    resume_path: str | Path | None = None,
    dataset_db: str | Path | None = None,
) -> list[str]:
    task_type = task.get("task_type", "")
    if task_type == "training":
        payload = task.get("payload", {})
        return build_training_command(
            coordinator_url,
            node_id,
            job_id=str(task.get("job_id") or payload.get("job_id") or ""),
            model_artifact=str(payload.get("model_artifact", "openai-community/gpt2")),
            dataset_artifact=str(payload.get("dataset_artifact", "")),
            epochs=int(payload.get("epochs", 1)),
            batch_size=int(payload.get("batch_size", 1)),
            world_size=int(payload.get("world_size", 1)),
            rank=int(payload.get("rank", 0)),
            master_addr=str(payload.get("master_addr", "127.0.0.1")),
            master_port=int(payload.get("master_port", 29500)),
            seq_length=int(payload.get("seq_length", 32)),
            validation_fraction=float(payload.get("validation_fraction", 0.1)),
            seed=int(payload.get("seed", 42)),
            synthetic=bool(payload.get("synthetic", False)),
            resume_path=resume_path,
            dataset_db=dataset_db,
        )
    if task_type == "storage":
        if storage_path is None or request_file is None or result_file is None:
            raise ValueError(
                "tarefa storage exige storage_path, request_file e result_file"
            )
        return build_storage_command(storage_path, request_file, result_file)
    if task_type == "inference":
        if request_file is None or result_file is None:
            raise ValueError(
                "tarefa inference exige request_file e result_file"
            )
        return build_inference_command(request_file, result_file)
    if task_type == "agent":
        if request_file is None or result_file is None:
            raise ValueError("tarefa agent exige request_file e result_file")
        if workspace_root is None:
            workspace_root = resolve_agent_workspace_root(None)
        return build_agent_command(
            workspace_root,
            request_file,
            result_file,
            allowed_roots=allowed_roots,
        )
    raise NotImplementedError(f"runtime não implementado para tarefa {task_type}")


def _post_json(url: str, payload: dict) -> httpx.Response:
    with httpx.Client(timeout=10) as client:
        return client.post(url, json=payload)


def _renew_interval(task: dict) -> float:
    return max(1.0, int(task.get("lease_seconds", 30)) / 3.0)


def _start_worker(command: list[str]) -> subprocess.Popen:
    if _worker_log_path is not None:
        _worker_log_path.parent.mkdir(parents=True, exist_ok=True)
        with _worker_log_path.open("a", encoding="utf-8") as handle:
            return subprocess.Popen(
                command,
                cwd=Path.cwd(),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
    return subprocess.Popen(command, cwd=Path.cwd())


def poll_and_run_task(
    coordinator_url: str,
    node_id: str,
    storage_path: str | Path | None = None,
    *,
    runtime: NodeRuntime | None = None,
    workspace_root: str | Path | None = None,
    allowed_roots: list[str | Path] | str | None = None,
) -> None:
    rt = runtime or DEFAULT_RUNTIME
    try:
        with httpx.Client(timeout=10) as client:
            response = client.get(f"{coordinator_url}/v1/tasks/next/{node_id}")
        if response.status_code != 200:
            return
        task = response.json()
        request_file: Path | None = None
        result_file: Path | None = None
        storage_root: Path | None = None
        agent_root: Path | None = None
        resume_path: str | None = None
        dataset_db: Path | None = None
        task_type = task.get("task_type")
        try:
            if task_type == "storage":
                storage_root, request_file, result_file = _prepare_storage_files(
                    task, storage_path
                )
            elif task_type in ("inference", "agent"):
                agent_root, request_file, result_file = _prepare_worker_files(
                    task, resolve_agent_workspace_root(workspace_root)
                )
            if task_type == "training":
                payload = task.get("payload") or {}
                resume_path = _download_resume_checkpoint(coordinator_url, task)
                if not bool(payload.get("synthetic", False)):
                    dataset_db = _sync_training_dataset(
                        coordinator_url,
                        str(payload.get("dataset_artifact") or ""),
                        Path.cwd() / "data" / "enxame.sqlite3",
                    )
            command = build_task_command(
                task,
                coordinator_url,
                node_id,
                storage_path=storage_root,
                workspace_root=agent_root,
                allowed_roots=allowed_roots,
                request_file=request_file,
                result_file=result_file,
                resume_path=resume_path,
                dataset_db=dataset_db,
            )
        except (NotImplementedError, ValueError, OSError, httpx.HTTPError) as error:
            for path in (request_file, result_file):
                if path is not None:
                    path.unlink(missing_ok=True)
            logger.warning(
                "Tarefa %s (%s) recusada: %s",
                task.get("task_id"),
                task.get("task_type"),
                error,
            )
            rt.log_event(
                f"Tarefa {task.get('task_id')} ({task.get('task_type')}) recusada: {error}",
                task_id=str(task.get("task_id") or ""),
                task_type=str(task.get("task_type") or ""),
                status="failed",
            )
            _post_json(
                f"{coordinator_url}/v1/tasks/{task['task_id']}/fail",
                {"lease_id": task["lease_id"], "error": str(error)},
            )
            return
        logger.info(
            "Executando tarefa %s (%s)", task.get("task_id"), task.get("task_type")
        )
        process = _start_worker(command)
        rt.task_started(
            str(task["task_id"]), str(task.get("task_type") or "")
        )
        _active_tasks[task["task_id"]] = {
            "task": task,
            "process": process,
            "lease_id": task["lease_id"],
            "coordinator_url": coordinator_url,
            "next_renew": time.monotonic() + _renew_interval(task),
            "request_file": request_file,
            "result_file": result_file,
        }
        _post_json(
            f"{coordinator_url}/v1/tasks/{task['task_id']}/status",
            {
                "lease_id": task["lease_id"],
                "status": "running",
                "message": "worker iniciado",
            },
        )
    except httpx.HTTPError as error:
        logger.warning("Falha ao consultar tarefa: %s", error)


def _read_worker_result(result_file: Path | str | None) -> dict | None:
    if result_file is None:
        return None
    path = Path(result_file)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Resultado do worker inválido em %s: %s", path, error)
        return None
    return data if isinstance(data, dict) else None


def _cleanup_task_files(execution: dict) -> None:
    for key in ("request_file", "result_file"):
        value = execution.get(key)
        if not value:
            continue
        try:
            Path(value).unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Falha ao remover arquivo temporário %s: %s", value, error)


def service_active_tasks(*, runtime: NodeRuntime | None = None) -> None:
    rt = runtime or DEFAULT_RUNTIME
    for task_id, execution in list(_active_tasks.items()):
        process = execution["process"]
        coordinator_url = execution["coordinator_url"]
        lease_id = execution["lease_id"]
        returncode = process.poll()
        if returncode is not None:
            worker_result = _read_worker_result(execution.get("result_file"))
            _cleanup_task_files(execution)
            try:
                worker_error = (
                    worker_result.get("error")
                    if isinstance(worker_result, dict)
                    else None
                )
                if returncode == 0 and not worker_error:
                    result_payload: dict = {"returncode": 0}
                    if worker_result is not None:
                        result_payload["worker_result"] = worker_result
                    _post_json(
                        f"{coordinator_url}/v1/tasks/{task_id}/complete",
                        {"lease_id": lease_id, "result": result_payload},
                    )
                    logger.info("Tarefa %s concluída com sucesso", task_id)
                    rt.task_finished(task_id, "completed")
                else:
                    error_message = f"worker finalizou com código {returncode}"
                    if isinstance(worker_error, dict):
                        error_message = (
                            f"{error_message}: {worker_error.get('type', 'erro')}: "
                            f"{worker_error.get('message', '')}"
                        )
                    _post_json(
                        f"{coordinator_url}/v1/tasks/{task_id}/fail",
                        {
                            "lease_id": lease_id,
                            "error": error_message,
                        },
                    )
                    logger.warning(
                        "Tarefa %s falhou: %s", task_id, error_message
                    )
                    rt.task_finished(task_id, "failed", detail=error_message)
            except httpx.HTTPError as error:
                logger.warning("Falha ao reportar tarefa %s: %s", task_id, error)
                rt.task_finished(
                    task_id, "report_error", detail=f"falha ao reportar: {error}"
                )
            _active_tasks.pop(task_id, None)
            continue

        now = time.monotonic()
        if now >= execution["next_renew"]:
            try:
                with httpx.Client(timeout=10) as client:
                    response = client.post(
                        f"{coordinator_url}/v1/tasks/{task_id}/lease/renew",
                        json={"lease_id": lease_id},
                    )
                if response.status_code in (404, 409):
                    logger.warning(
                        "Lease perdido para tarefa %s; encerrando worker", task_id
                    )
                    process.terminate()
                    _cleanup_task_files(execution)
                    _active_tasks.pop(task_id, None)
                    rt.task_finished(
                        task_id,
                        "lease_lost",
                        detail="lease expirado ou inválido; worker encerrado",
                    )
                else:
                    execution["next_renew"] = now + _renew_interval(execution["task"])
            except httpx.HTTPError as error:
                logger.warning(
                    "Falha ao renovar lease da tarefa %s: %s", task_id, error
                )


def heartbeat_loop(
    coordinator_url: str,
    node_id: str,
    interval: int,
    config: dict | None = None,
    *,
    runtime: NodeRuntime | None = None,
) -> None:
    rt = runtime or DEFAULT_RUNTIME
    memory = psutil.virtual_memory()
    payload = {
        "node_id": node_id,
        "status": "ready",
        "active_jobs": [],
        "available_ram_gb": round(memory.available / (1024**3), 2),
        "available_vram_gb": 0,
        "load_percent": psutil.cpu_percent(interval=None),
    }
    tick = max(0.05, min(1.0, float(interval)))
    next_heartbeat = 0.0
    next_poll = 0.0

    with httpx.Client(timeout=10) as client:
        while True:
            now = time.monotonic()
            service_active_tasks(runtime=rt)
            if now >= next_heartbeat:
                payload["active_jobs"] = list(_active_tasks.keys())
                payload["load_percent"] = psutil.cpu_percent(interval=None)
                try:
                    response = client.post(
                        f"{coordinator_url}/v1/nodes/{node_id}/heartbeat",
                        json=payload,
                    )
                    if response.status_code == 404 and config is not None:
                        logger.warning(
                            "Nó %s não encontrado no coordenador; registrando novamente",
                            node_id,
                        )
                        node = register(coordinator_url, config)
                        rt.mark_registered(node)
                        response = client.post(
                            f"{coordinator_url}/v1/nodes/{node_id}/heartbeat",
                            json=payload,
                        )
                    response.raise_for_status()
                    rt.mark_heartbeat()
                except (httpx.HTTPError, OSError) as error:
                    logger.warning("heartbeat falhou: %s", error)
                    rt.mark_heartbeat_error(error)
                next_heartbeat = time.monotonic() + interval
            if now >= next_poll:
                storage_path = (config or {}).get("storage_path")
                workspace_root = (config or {}).get("agent_workspace_root")
                allowed_roots = (config or {}).get("agent_allowed_roots")
                poll_and_run_task(
                    coordinator_url,
                    node_id,
                    storage_path,
                    runtime=rt,
                    workspace_root=workspace_root,
                    allowed_roots=allowed_roots,
                )
                poll_and_run_job(coordinator_url, node_id)
                next_poll = time.monotonic() + interval
            time.sleep(tick)


def poll_and_run_job(coordinator_url: str, node_id: str) -> None:
    try:
        with httpx.Client(timeout=10) as client:
            response = client.get(f"{coordinator_url}/v1/jobs/next/{node_id}")
            if response.status_code != 200:
                return
            payload = response.json()
            job = payload.get("job")
            assignment = payload.get("assignment")
            if not job or not assignment:
                return
            if job["job_id"] in _launched_jobs:
                return

        resume_path = _latest_checkpoint(Path.cwd() / "checkpoints") or None
        try:
            dataset_db = _sync_training_dataset(
                coordinator_url,
                str(job.get("dataset_artifact") or ""),
                Path.cwd() / "data" / "enxame.sqlite3",
            )
        except (ValueError, OSError, httpx.HTTPError) as error:
            logger.warning(
                "Falha ao sincronizar dataset do job %s: %s",
                job["job_id"],
                error,
            )
            return
        command = build_training_command(
            coordinator_url,
            node_id,
            job_id=job["job_id"],
            model_artifact=job.get("model_artifact", "openai-community/gpt2"),
            dataset_artifact=job.get("dataset_artifact", ""),
            epochs=int(job.get("epochs", 1)),
            batch_size=int(job.get("batch_size", 1)),
            world_size=int(assignment["world_size"]),
            rank=int(assignment["rank"]),
            master_addr=assignment.get("master_addr", "127.0.0.1"),
            master_port=int(assignment.get("master_port", 29500)),
            resume_path=resume_path,
            dataset_db=dataset_db,
        )
        logger.info("Executando job automático: %s", job["job_id"])
        _start_worker(command)
        _launched_jobs.add(job["job_id"])
    except httpx.HTTPError as error:
        logger.warning("Falha ao consultar job: %s", error)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enxame node agent")
    parser.add_argument("--config", required=True)
    parser.add_argument("--interval", type=int, default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument(
        "--local-port",
        type=int,
        default=None,
        help="Porta do painel/API local em 127.0.0.1 (padrão: config local_api_port ou 8787)",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    raw_config = config_path.read_text(encoding="utf-8")
    config = json.loads(raw_config)
    log_file = args.log_file or config.get("log_file")
    if not log_file:
        log_file = str(Path.cwd() / "logs" / "node-agent.log")
    configure_logging(log_file)
    coordinator_url = config["coordinator_url"].rstrip("/")
    interval = args.interval if args.interval is not None else int(config.get("interval_seconds", 10))
    interval = max(1, interval)
    runtime = DEFAULT_RUNTIME
    storage_root = resolve_storage_path(config.get("storage_path"))
    runtime.configure(
        config,
        config_path=config_path,
        storage_path=storage_root,
        log_file=log_file,
    )
    local_port = (
        args.local_port
        if args.local_port is not None
        else int(config.get("local_api_port", 8787))
    )
    server: LocalNodeServer | None = None
    peer_server: PeerServer | None = None
    node_id = config.get("node_id") or socket.gethostname()
    if bool(config.get("p2p_enabled")):
        try:
            bind_host = str(config.get("p2p_bind_host") or "127.0.0.1").strip()
            bind_port = int(config.get("p2p_port") or 0)
            block_size = int(config.get("p2p_block_size") or DEFAULT_BLOCK_SIZE)
            peer_server = PeerServer(
                storage_root,
                node_id,
                host=bind_host,
                port=bind_port,
                block_size=block_size,
            ).start()
            peer_url = peer_urls_from_config(
                config, actual_port=peer_server.httpd.server_address[1]
            )
            config["_resolved_peer_url"] = peer_url
            runtime.set_p2p(
                peer_url,
                bind_host=bind_host,
                port=int(peer_server.httpd.server_address[1]),
                block_size=block_size,
            )
            logger.info("Servidor P2P do nó: %s", peer_url)
            runtime.log_event(f"Servidor P2P do nó disponível em {peer_url}")
        except (OSError, ValueError) as error:
            logger.warning("Não foi possível abrir o servidor P2P: %s", error)
            runtime.log_event(f"Servidor P2P não iniciado: {error}")
            peer_server = None
    try:
        server = LocalNodeServer(runtime, host="127.0.0.1", port=local_port)
        server.start()
        logger.info("Painel e API local: %s", server.url)
        runtime.log_event(f"Painel local disponível em {server.url}")
    except OSError as error:
        logger.warning(
            "Não foi possível abrir o painel local na porta %s: %s",
            local_port,
            error,
        )
        runtime.log_event(f"Painel local não iniciado: {error}")
        server = None
    logger.info(
        "Agente do nó iniciado: node_id=%s coordenador=%s intervalo=%ss",
        config.get("node_id") or socket.gethostname(),
        coordinator_url,
        interval,
    )
    try:
        node = register_with_retry(coordinator_url, config, runtime=runtime)
        logger.info("Nó registrado: %s", json.dumps(node, ensure_ascii=False))
        if peer_server is not None:
            try:
                announced = announce_local_artifacts(
                    coordinator_url, node["node_id"], storage_root
                )
                logger.info(
                    "Artefatos P2P anunciados: %s", announced.get("count", 0)
                )
            except (httpx.HTTPError, OSError) as error:
                logger.warning("Falha ao anunciar artefatos P2P: %s", error)
        heartbeat_loop(
            coordinator_url, node["node_id"], interval, config, runtime=runtime
        )
    except KeyboardInterrupt:
        logger.info("Agente do nó encerrado pelo usuário")
    finally:
        if server is not None:
            server.stop()
        if peer_server is not None:
            peer_server.stop()


if __name__ == "__main__":
    main()

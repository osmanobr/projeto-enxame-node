"""Estado em memória compartilhado entre o daemon do nó e o painel local."""

from __future__ import annotations

import copy
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class NodeRuntime:
    """Estado observável do nó local, seguro para leitura por threads."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.node_id: str | None = None
            self.coordinator_url: str | None = None
            self.roles: list[str] = []
            self.limits: dict[str, Any] = {}
            self.interval_seconds: int | None = None
            self.storage_path: str | None = None
            self.storage_path_config: str | None = None
            self.agent_workspace_root: str | None = None
            self.agent_allowed_roots: list[str] = []
            self.config: dict[str, Any] = {}
            self.config_path: str | None = None
            self.log_file: str | None = None
            self.worker_log_file: str | None = None
            self.coordinator_connected = False
            self.coordinator_error: str | None = None
            self.coordinator_status: str | None = None
            self.registered_at: str | None = None
            self.last_heartbeat_at: str | None = None
            self.last_heartbeat_error: str | None = None
            self.peer_url: str | None = None
            self.p2p: dict[str, Any] = {"enabled": False}
            self.active_tasks: dict[str, dict[str, Any]] = {}
            self._events: list[dict[str, Any]] = []

    def configure(
        self,
        config: dict[str, Any],
        *,
        config_path: str | Path | None = None,
        storage_path: str | Path | None = None,
        log_file: str | Path | None = None,
        worker_log_file: str | Path | None = None,
    ) -> None:
        with self._lock:
            self.node_id = config.get("node_id")
            self.coordinator_url = str(config.get("coordinator_url") or "").rstrip("/")
            self.roles = list(config.get("roles") or [])
            self.limits = dict(config.get("limits") or {})
            interval = config.get("interval_seconds")
            self.interval_seconds = int(interval) if interval is not None else None
            configured_storage = config.get("storage_path")
            self.storage_path = str(storage_path) if storage_path else (
                str(configured_storage) if configured_storage else None
            )
            self.storage_path_config = (
                str(configured_storage) if configured_storage else None
            )
            configured_workspace_root = config.get("agent_workspace_root")
            self.agent_workspace_root = (
                str(configured_workspace_root)
                if configured_workspace_root
                else None
            )
            raw_allowed_roots = config.get("agent_allowed_roots")
            if isinstance(raw_allowed_roots, (list, tuple)):
                self.agent_allowed_roots = [
                    str(item) for item in raw_allowed_roots if str(item).strip()
                ]
            elif isinstance(raw_allowed_roots, str) and raw_allowed_roots.strip():
                self.agent_allowed_roots = [raw_allowed_roots.strip()]
            else:
                self.agent_allowed_roots = []
            self.config = copy.deepcopy(config)
            self.config_path = str(config_path) if config_path else None
            self.log_file = str(log_file) if log_file else None
            if worker_log_file:
                self.worker_log_file = str(worker_log_file)
            elif log_file:
                self.worker_log_file = str(Path(log_file).with_name("workers.log"))
            else:
                self.worker_log_file = None
            self.coordinator_connected = False
            self.coordinator_error = None
            self.coordinator_status = None
            self.registered_at = None
            self.last_heartbeat_at = None
            self.last_heartbeat_error = None
            self.peer_url = str(config.get("peer_url") or config.get("_resolved_peer_url") or "") or None
            self.p2p = {"enabled": bool(config.get("p2p_enabled"))}
            self.active_tasks = {}
            self._events = []

    def config_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.config)

    def set_p2p(self, peer_url: str | None, **details: Any) -> None:
        with self._lock:
            self.peer_url = str(peer_url) if peer_url else None
            if self.peer_url:
                self.config["_resolved_peer_url"] = self.peer_url
            state = {"enabled": bool(peer_url)}
            state.update(details)
            self.p2p = state

    def mark_registered(self, node: dict[str, Any]) -> None:
        with self._lock:
            now = _now_iso()
            self.coordinator_connected = True
            self.coordinator_error = None
            self.registered_at = now
            self.coordinator_status = str(node.get("status") or "registering")
            if node.get("node_id"):
                self.node_id = node["node_id"]
            self._append_event("Nó registrado no coordenador")

    def mark_register_error(self, error: Any) -> None:
        with self._lock:
            self.coordinator_connected = False
            self.coordinator_error = str(error)
            self._append_event(f"Falha ao registrar no coordenador: {error}")

    def mark_heartbeat(self, node: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.coordinator_connected = True
            self.coordinator_error = None
            self.last_heartbeat_error = None
            self.last_heartbeat_at = _now_iso()
            if isinstance(node, dict):
                if node.get("status"):
                    self.coordinator_status = str(node["status"])
            else:
                self.coordinator_status = "ready"

    def mark_heartbeat_error(self, error: Any) -> None:
        with self._lock:
            self.coordinator_connected = False
            self.last_heartbeat_error = str(error)
            self.coordinator_error = str(error)

    def task_started(self, task_id: str, task_type: str) -> None:
        with self._lock:
            self.active_tasks[task_id] = {
                "task_id": task_id,
                "task_type": task_type,
                "started_at": _now_iso(),
            }
            self._append_event(
                f"Tarefa {task_id} ({task_type}) iniciada",
                task_id=task_id,
                task_type=task_type,
                status="running",
            )

    def task_finished(self, task_id: str, status: str, detail: str = "") -> None:
        with self._lock:
            task = self.active_tasks.pop(task_id, None)
            task_type = task.get("task_type") if task else None
            message = f"Tarefa {task_id} terminou: {status}"
            if detail:
                message = f"{message} ({detail})"
            self._append_event(
                message,
                task_id=task_id,
                task_type=task_type,
                status=status,
            )

    def log_event(
        self,
        message: str,
        *,
        task_id: str | None = None,
        task_type: str | None = None,
        status: str | None = None,
    ) -> None:
        with self._lock:
            self._append_event(
                message, task_id=task_id, task_type=task_type, status=status
            )

    def _append_event(
        self,
        message: str,
        *,
        task_id: str | None = None,
        task_type: str | None = None,
        status: str | None = None,
    ) -> None:
        self._events.append(
            {
                "timestamp": _now_iso(),
                "message": message,
                "task_id": task_id,
                "task_type": task_type,
                "status": status,
            }
        )
        if len(self._events) > 100:
            del self._events[:-100]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            active = sorted(
                (dict(item) for item in self.active_tasks.values()),
                key=lambda item: item.get("started_at") or "",
            )
            return {
                "node_id": self.node_id,
                "coordinator_url": self.coordinator_url,
                "roles": list(self.roles),
                "limits": copy.deepcopy(self.limits),
                "interval_seconds": self.interval_seconds,
                "storage_path": self.storage_path,
                "storage_path_config": self.storage_path_config,
                "agent_workspace_root": self.agent_workspace_root,
                "agent_allowed_roots": list(self.agent_allowed_roots),
                "config_path": self.config_path,
                "log_file": self.log_file,
                "worker_log_file": self.worker_log_file,
                "coordinator_connected": self.coordinator_connected,
                "coordinator_error": self.coordinator_error,
                "coordinator_status": self.coordinator_status,
                "registered_at": self.registered_at,
                "last_heartbeat_at": self.last_heartbeat_at,
                "last_heartbeat_error": self.last_heartbeat_error,
                "peer_url": self.peer_url,
                "p2p": copy.deepcopy(self.p2p),
                "active_tasks": active,
                "recent_events": [dict(item) for item in self._events[-25:]],
            }


DEFAULT_RUNTIME = NodeRuntime()

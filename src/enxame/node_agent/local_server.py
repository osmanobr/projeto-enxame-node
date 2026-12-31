"""API local e painel do daemon do nó, servidos em 127.0.0.1."""

from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from enxame.node_agent.content_store import (
    ArtifactNotFoundError,
    ArtifactPinnedError,
    ContentStore,
    ContentStoreError,
    InvalidHashError,
)
from enxame.node_agent.runtime import NodeRuntime

logger = logging.getLogger("enxame.node_agent.local_server")

_MAX_JSON_BODY = 2 * 1024 * 1024
_MAX_LOG_LINES = 500
_MAX_LOG_TAIL_BYTES = 256 * 1024

_FALLBACK_PANEL = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><title>Enxame — Painel local</title></head>
<body><h1>Enxame — Painel local do nó</h1>
<p>O arquivo do painel não foi encontrado em <code>apps/node-panel/index.html</code>.</p>
<p>A API local continua disponível em <code>/api/v1/local/status</code>.</p></body></html>
"""


class LocalApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def tail_lines(path: str | Path, lines: int) -> list[str]:
    target = Path(path)
    if not target.is_file():
        return []
    with target.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        start = max(0, size - _MAX_LOG_TAIL_BYTES)
        handle.seek(start)
        data = handle.read()
    text = data.decode("utf-8", errors="replace")
    result = text.splitlines()
    if start > 0 and result:
        result = result[1:]
    return result[-lines:]


def _response_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, (dict, list)):
            return json.dumps(detail, ensure_ascii=False)
        if detail:
            return str(detail)
    return json.dumps(data, ensure_ascii=False)


class _LocalHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    owner: "LocalNodeServer"


class _LocalHandler(BaseHTTPRequestHandler):
    server_version = "EnxameLocal/0.1"

    @property
    def owner(self) -> "LocalNodeServer":
        return self.server.owner  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        raw_length = self.headers.get("Content-Length")
        if not raw_length:
            return {}
        try:
            length = int(raw_length)
        except ValueError as error:
            raise LocalApiError(400, "Content-Length inválido") from error
        if length <= 0:
            return {}
        if length > _MAX_JSON_BODY:
            raise LocalApiError(413, "corpo da requisição grande demais")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LocalApiError(400, f"JSON inválido: {error}") from error
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise LocalApiError(400, "o corpo JSON deve ser um objeto")
        return data

    def _route(self, method: str) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path != "/":
            path = path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        owner = self.owner
        if method == "GET":
            if path == "/health":
                state = owner.runtime.snapshot()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "enxame-node-local",
                        "node_id": state.get("node_id"),
                    },
                )
                return
            if path in ("/", "/panel"):
                self._send_bytes(
                    200,
                    owner.panel_html().encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if path == "/api/v1/local/status":
                self._send_json(200, owner.local_status())
                return
            if path == "/api/v1/logs":
                file_name = (query.get("file") or ["node"])[0]
                try:
                    lines = int((query.get("lines") or ["100"])[0])
                except ValueError as error:
                    raise LocalApiError(400, "lines deve ser um número inteiro") from error
                self._send_json(200, owner.logs(file_name, lines))
                return
            if path == "/api/v1/auth/me":
                self._send_json(200, owner.auth_me())
                return
            if path == "/api/v1/overview":
                self._send_json(200, owner.overview())
                return
            if path == "/api/v1/projects":
                self._send_json(200, owner.list_projects())
                return
            if path.startswith("/api/v1/tasks/"):
                task_id = unquote(path[len("/api/v1/tasks/"):])
                if not task_id or "/" in task_id:
                    raise LocalApiError(404, "tarefa não encontrada")
                self._send_json(200, owner.get_task(task_id))
                return
            if path == "/api/v1/cache":
                self._send_json(200, owner.cache_view())
                return
            if path == "/api/v1/models":
                self._send_json(200, owner.list_models())
                return
            if path.startswith("/api/v1/models/"):
                model_id = unquote(path[len("/api/v1/models/"):])
                if not model_id:
                    raise LocalApiError(404, "modelo não encontrado")
                self._send_json(200, owner.get_model(model_id))
                return
            if path == "/api/v1/memories":
                self._send_json(200, owner.list_memories())
                return
            if path == "/api/v1/conversations":
                self._send_json(200, owner.list_conversations())
                return
            if path.startswith("/api/v1/conversations/") and path.endswith("/messages"):
                middle = path[len("/api/v1/conversations/"):-len("/messages")]
                conversation_id = unquote(middle.rstrip("/"))
                if not conversation_id or "/" in conversation_id:
                    raise LocalApiError(404, "conversa não encontrada")
                self._send_json(200, owner.conversation_messages(conversation_id))
                return
            raise LocalApiError(404, "rota local não encontrada")

        if method == "POST":
            body = self._read_json()
            if path == "/api/v1/connect":
                self._send_json(200, owner.connect())
                return
            if path == "/api/v1/auth/login":
                self._send_json(200, owner.login(body))
                return
            if path == "/api/v1/auth/logout":
                self._send_json(200, owner.logout())
                return
            if path == "/api/v1/projects":
                self._send_json(201, owner.create_project(body))
                return
            if path.startswith("/api/v1/projects/") and path.endswith("/run-task"):
                middle = path[len("/api/v1/projects/"):-len("/run-task")]
                project_id = unquote(middle.rstrip("/"))
                if not project_id or "/" in project_id:
                    raise LocalApiError(404, "projeto não encontrado")
                self._send_json(201, owner.run_project_task(project_id, body))
                return
            if path == "/api/v1/cache/action":
                self._send_json(200, owner.cache_action(body))
                return
            if path == "/api/v1/chat":
                self._send_json(200, owner.chat(body))
                return
            if path == "/api/v1/agent/run":
                self._send_json(200, owner.agent_run(body))
                return
            if path == "/api/v1/inference":
                self._send_json(200, owner.inference(body))
                return
            if path == "/api/v1/memories":
                self._send_json(201, owner.create_memory(body))
                return
            if path == "/api/v1/models/register":
                self._send_json(201, owner.register_model(body))
                return
            if path == "/api/v1/models/benchmark":
                self._send_json(200, owner.benchmark_model(body))
                return
            raise LocalApiError(404, "rota local não encontrada")

        if method == "DELETE":
            if path.startswith("/api/v1/memories/"):
                memory_id = unquote(path[len("/api/v1/memories/"):])
                if not memory_id or "/" in memory_id:
                    raise LocalApiError(404, "memória não encontrada")
                self._send_json(200, owner.delete_memory(memory_id))
                return
            raise LocalApiError(404, "rota local não encontrada")

        raise LocalApiError(405, "método não permitido")

    def _handle(self, method: str) -> None:
        try:
            self._route(method)
        except LocalApiError as error:
            self._send_json(error.status, {"detail": error.detail})
        except Exception as error:  # nunca derrubar o daemon por causa do painel
            logger.exception("Erro no painel local: %s", error)
            self._send_json(500, {"detail": f"erro interno no painel local: {error}"})

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")


class LocalNodeServer:
    """Servidor HTTP local do daemon (painel + API em 127.0.0.1)."""

    def __init__(
        self,
        runtime: NodeRuntime,
        *,
        host: str = "127.0.0.1",
        port: int = 8787,
        coordinator_timeout: float = 5.0,
        panel_path: str | Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.host = host
        self.port = int(port)
        self.coordinator_timeout = float(coordinator_timeout)
        self.panel_path = (
            Path(panel_path)
            if panel_path
            else Path(__file__).resolve().parents[3] / "apps" / "node-panel" / "index.html"
        )
        self._session_lock = threading.RLock()
        self._token: str | None = None
        self._user: dict | None = None
        self.httpd = _LocalHTTPServer((self.host, self.port), _LocalHandler)
        self.httpd.owner = self
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host = self.host
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        port = self.httpd.server_address[1]
        return f"http://{host}:{port}"

    def start(self) -> "LocalNodeServer":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name="enxame-local-panel",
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

    # ------------------------------------------------------------------
    # Sessão do coordenador (token mantido apenas em memória)
    # ------------------------------------------------------------------
    def _session_snapshot(self) -> tuple[str | None, dict | None]:
        with self._session_lock:
            return self._token, dict(self._user) if self._user else None

    def _set_session(self, token: str, user: dict) -> None:
        with self._session_lock:
            self._token = token
            self._user = dict(user)

    def _clear_session(self) -> None:
        with self._session_lock:
            self._token = None
            self._user = None

    def _coordinator_base(self) -> str:
        return (self.runtime.coordinator_url or "").rstrip("/")

    def _request_coordinator(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        json_body: dict | None = None,
        data: dict | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        base = self._coordinator_base()
        if not base:
            raise LocalApiError(409, "coordenador ainda não configurado neste nó")
        headers = {}
        if token:
            headers["Cookie"] = f"token={token}"
        try:
            with httpx.Client(
                timeout=timeout or self.coordinator_timeout,
                follow_redirects=True,
            ) as client:
                if method == "GET":
                    return client.get(f"{base}{path}", headers=headers)
                if method == "POST":
                    return client.post(
                        f"{base}{path}",
                        headers=headers,
                        json=json_body,
                        data=data,
                    )
                if method == "DELETE":
                    return client.delete(f"{base}{path}", headers=headers)
                raise LocalApiError(405, "método não suportado no proxy do coordenador")
        except httpx.HTTPError as error:
            raise LocalApiError(
                502, f"Não foi possível falar com o coordenador ({base}): {error}"
            ) from error

    def _require_token(self) -> str:
        token, _ = self._session_snapshot()
        if not token:
            raise LocalApiError(
                401,
                "login necessário; use enxame login --username SEU_USUARIO --password SUA_SENHA",
            )
        return token

    def _coordinator_auth_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        timeout: float | None = None,
    ) -> Any:
        token = self._require_token()
        response = self._request_coordinator(
            method, path, token=token, json_body=json_body, timeout=timeout
        )
        if response.status_code == 401:
            self._clear_session()
            raise LocalApiError(401, "sessão expirada; faça login novamente")
        if response.status_code >= 400:
            raise LocalApiError(response.status_code, _response_detail(response))
        try:
            return response.json()
        except ValueError as error:
            raise LocalApiError(502, "resposta inválida do coordenador") from error

    # ------------------------------------------------------------------
    # Painel e status local
    # ------------------------------------------------------------------
    def panel_html(self) -> str:
        try:
            return self.panel_path.read_text(encoding="utf-8")
        except OSError:
            return _FALLBACK_PANEL

    def local_status(self) -> dict:
        state = self.runtime.snapshot()
        storage_stats = None
        storage_error = None
        storage_path = state.get("storage_path")
        if storage_path:
            try:
                store = ContentStore(storage_path)
                storage_stats = store.stats()
            except (ContentStoreError, OSError) as error:
                storage_error = str(error)
        return {
            "service": "enxame-node-local",
            "version": "0.1.0",
            "node_id": state.get("node_id"),
            "coordinator_url": state.get("coordinator_url") or None,
            "coordinator_connected": bool(state.get("coordinator_connected")),
            "coordinator_status": state.get("coordinator_status"),
            "coordinator_error": state.get("coordinator_error"),
            "registered_at": state.get("registered_at"),
            "last_heartbeat_at": state.get("last_heartbeat_at"),
            "last_heartbeat_error": state.get("last_heartbeat_error"),
            "roles": state.get("roles") or [],
            "limits": state.get("limits") or {},
            "interval_seconds": state.get("interval_seconds"),
            "storage_path": storage_path,
            "agent_workspace_root": state.get("agent_workspace_root"),
            "agent_allowed_roots": state.get("agent_allowed_roots") or [],
            "peer_url": state.get("peer_url"),
            "p2p": state.get("p2p") or {"enabled": False},
            "storage": storage_stats,
            "storage_error": storage_error,
            "active_tasks": state.get("active_tasks") or [],
            "recent_events": state.get("recent_events") or [],
            "logs": {
                "node": state.get("log_file"),
                "workers": state.get("worker_log_file"),
            },
            "config_path": state.get("config_path"),
            "pid": os.getpid(),
            "local_api_url": self.url,
            "panel_url": f"{self.url}/",
            "checked_at": _now_iso(),
        }

    def logs(self, file_name: str, lines: int = 100) -> dict:
        name = str(file_name or "node").strip().lower()
        if name not in ("node", "workers"):
            raise LocalApiError(400, "arquivo de log inválido; use node ou workers")
        count = max(1, min(_MAX_LOG_LINES, int(lines)))
        state = self.runtime.snapshot()
        path_value = (
            state.get("log_file") if name == "node" else state.get("worker_log_file")
        )
        if not path_value:
            return {
                "file": name,
                "path": None,
                "exists": False,
                "lines": [],
                "count": 0,
            }
        path = Path(path_value)
        exists = path.is_file()
        tail = tail_lines(path, count) if exists else []
        return {
            "file": name,
            "path": str(path),
            "exists": exists,
            "lines": tail,
            "count": len(tail),
        }

    def connect(self) -> dict:
        config = self.runtime.config_snapshot()
        base = self._coordinator_base()
        if not config or not base:
            raise LocalApiError(409, "nó ainda não configurado para conectar")
        from enxame.node_agent.agent import register

        try:
            node = register(base, config)
        except (httpx.HTTPError, OSError) as error:
            self.runtime.mark_register_error(error)
            raise LocalApiError(
                502, f"Não foi possível registrar no coordenador: {error}"
            ) from error
        self.runtime.mark_registered(node)
        return {"connected": True, "node": node}

    # ------------------------------------------------------------------
    # Login e proxy autenticado do coordenador
    # ------------------------------------------------------------------
    def login(self, body: dict) -> dict:
        username = str(body.get("username") or "").strip()
        password = str(body.get("password") or "")
        if not username or not password:
            raise LocalApiError(400, "informe usuário e senha")
        response = self._request_coordinator(
            "POST",
            "/v1/auth/login",
            data={"username": username, "password": password},
        )
        if response.status_code >= 400:
            detail = _response_detail(response)
            if response.status_code == 401:
                detail = detail or "usuário ou senha inválidos"
            raise LocalApiError(response.status_code, detail)
        try:
            data = response.json()
        except ValueError as error:
            raise LocalApiError(502, "resposta inválida do coordenador") from error
        token = data.get("token")
        user = data.get("user")
        if not token or not isinstance(user, dict):
            raise LocalApiError(502, "coordenador não retornou token de sessão")
        self._set_session(str(token), user)
        return {"authenticated": True, "user": user}

    def logout(self) -> dict:
        token, _ = self._session_snapshot()
        if token:
            try:
                self._request_coordinator(
                    "POST", "/v1/auth/logout", token=token, timeout=2.0
                )
            except LocalApiError:
                pass
        self._clear_session()
        return {"authenticated": False}

    def auth_me(self) -> dict:
        token = self._require_token()
        response = self._request_coordinator("GET", "/v1/auth/me", token=token)
        if response.status_code == 401:
            self._clear_session()
            raise LocalApiError(401, "sessão expirada; faça login novamente")
        if response.status_code >= 400:
            raise LocalApiError(response.status_code, _response_detail(response))
        try:
            user = response.json()
        except ValueError as error:
            raise LocalApiError(502, "resposta inválida do coordenador") from error
        cache_token, _ = self._session_snapshot()
        if cache_token:
            self._set_session(cache_token, user)
        return {"authenticated": True, "user": user}

    def list_projects(self) -> list:
        return self._coordinator_auth_json("GET", "/v1/projects")

    def create_project(self, body: dict) -> dict:
        payload: dict[str, Any] = {
            "name": body.get("name"),
            "dataset_artifact": body.get("dataset_artifact"),
        }
        for key in (
            "model_artifact",
            "strategy",
            "epochs",
            "batch_size",
        ):
            if body.get(key) is not None:
                payload[key] = body[key]
        return self._coordinator_auth_json("POST", "/v1/projects", json_body=payload)

    def run_project_task(self, project_id: str, body: dict) -> dict:
        options: dict[str, Any] = {}
        for key in (
            "synthetic",
            "seq_length",
            "validation_fraction",
            "seed",
            "lease_seconds",
            "max_attempts",
        ):
            if body.get(key) is not None:
                options[key] = body[key]
        return self._coordinator_auth_json(
            "POST", f"/v1/projects/{project_id}/run-task", json_body=options
        )

    # ------------------------------------------------------------------
    # Chat, agente, inferência, memórias e modelos (proxy autenticado)
    # ------------------------------------------------------------------
    def _coordinator_public_json(self, path: str) -> Any:
        response = self._request_coordinator("GET", path)
        if response.status_code >= 400:
            raise LocalApiError(response.status_code, _response_detail(response))
        try:
            return response.json()
        except ValueError as error:
            raise LocalApiError(502, "resposta inválida do coordenador") from error

    def list_models(self) -> Any:
        return self._coordinator_public_json("/v1/models")

    def get_model(self, model_id: str) -> Any:
        return self._coordinator_public_json(f"/v1/models/{model_id}")

    @staticmethod
    def _operation_timeout(body: dict, floor: float = 30.0) -> float:
        try:
            wait_seconds = float(body.get("wait_seconds") or 0)
        except (TypeError, ValueError):
            wait_seconds = 0.0
        return max(float(floor), wait_seconds + 15.0)

    def chat(self, body: dict) -> dict:
        return self._coordinator_auth_json(
            "POST",
            "/v1/chat",
            json_body=body,
            timeout=self._operation_timeout(body, floor=120.0),
        )

    def agent_run(self, body: dict) -> dict:
        return self._coordinator_auth_json(
            "POST",
            "/v1/agent/run",
            json_body=body,
            timeout=self._operation_timeout(body, floor=120.0),
        )

    def inference(self, body: dict) -> dict:
        return self._coordinator_auth_json(
            "POST",
            "/v1/inference",
            json_body=body,
            timeout=self._operation_timeout(body, floor=120.0),
        )

    def list_memories(self) -> Any:
        return self._coordinator_auth_json("GET", "/v1/memories")

    def create_memory(self, body: dict) -> dict:
        return self._coordinator_auth_json("POST", "/v1/memories", json_body=body)

    def delete_memory(self, memory_id: str) -> dict:
        token = self._require_token()
        response = self._request_coordinator(
            "DELETE", f"/v1/memories/{memory_id}", token=token
        )
        if response.status_code >= 400:
            raise LocalApiError(response.status_code, _response_detail(response))
        return response.json()

    def list_conversations(self) -> Any:
        return self._coordinator_auth_json("GET", "/v1/conversations")

    def conversation_messages(self, conversation_id: str) -> Any:
        return self._coordinator_auth_json(
            "GET", f"/v1/conversations/{conversation_id}/messages"
        )

    def register_model(self, body: dict) -> dict:
        return self._coordinator_auth_json(
            "POST",
            "/v1/models/register",
            json_body=body,
            timeout=self._operation_timeout(body, floor=60.0),
        )

    def benchmark_model(self, body: dict) -> dict:
        return self._coordinator_auth_json(
            "POST",
            "/v1/models/benchmark",
            json_body=body,
            timeout=self._operation_timeout(body, floor=180.0),
        )

    # ------------------------------------------------------------------
    # Visão pública do coordenador
    # ------------------------------------------------------------------
    def overview(self) -> dict:
        state = self.runtime.snapshot()
        token, user = self._session_snapshot()
        base = self._coordinator_base()
        result: dict[str, Any] = {
            "coordinator_online": False,
            "coordinator_url": base or None,
            "coordinator_error": None,
            "session": {
                "authenticated": bool(token),
                "user": user if token else None,
            },
            "health": None,
            "nodes": [],
            "jobs": [],
            "tasks": [],
            "datasets": [],
            "checkpoints": [],
            "anchors": [],
            "projects": None,
            "projects_error": None,
            "checked_at": _now_iso(),
        }
        if not base:
            result["coordinator_error"] = "coordenador não configurado"
            return result
        try:
            with httpx.Client(timeout=self.coordinator_timeout) as client:
                health = client.get(f"{base}/health")
                health.raise_for_status()
                result["health"] = health.json()
                endpoints = (
                    ("nodes", "/v1/nodes"),
                    ("jobs", "/v1/jobs"),
                    ("tasks", "/v1/tasks"),
                    ("datasets", "/v1/datasets"),
                    ("checkpoints", "/v1/checkpoints"),
                    ("anchors", "/v1/anchors"),
                )
                for key, path in endpoints:
                    response = client.get(f"{base}{path}")
                    response.raise_for_status()
                    data = response.json()
                    result[key] = data if isinstance(data, list) else []
                result["coordinator_online"] = True
                if token:
                    response = client.get(
                        f"{base}/v1/projects",
                        headers={"Cookie": f"token={token}"},
                    )
                    if response.status_code == 401:
                        self._clear_session()
                        result["session"] = {
                            "authenticated": False,
                            "user": None,
                        }
                        result["projects_error"] = "sessão expirada; faça login novamente"
                    elif response.status_code >= 400:
                        result["projects_error"] = _response_detail(response)
                    else:
                        projects = response.json()
                        result["projects"] = projects if isinstance(projects, list) else []
        except httpx.HTTPError as error:
            result["coordinator_online"] = False
            result["coordinator_error"] = f"Coordenador indisponível: {error}"
        return result

    def get_task(self, task_id: str) -> dict:
        response = self._request_coordinator("GET", f"/v1/tasks/{task_id}")
        if response.status_code >= 400:
            raise LocalApiError(response.status_code, _response_detail(response))
        try:
            return response.json()
        except ValueError as error:
            raise LocalApiError(502, "resposta inválida do coordenador") from error

    # ------------------------------------------------------------------
    # Cache local (ContentStore)
    # ------------------------------------------------------------------
    def _store(self) -> ContentStore:
        state = self.runtime.snapshot()
        root = state.get("storage_path") or state.get("storage_path_config")
        if not root:
            raise LocalApiError(409, "storage_path não configurado neste nó")
        try:
            return ContentStore(root)
        except OSError as error:
            raise LocalApiError(500, f"não foi possível abrir o cache local: {error}") from error

    def cache_view(self) -> dict:
        store = self._store()
        try:
            stats = store.stats()
            objects = store.list()
        except (ContentStoreError, OSError) as error:
            raise LocalApiError(500, f"falha ao ler o cache local: {error}") from error
        return {"root": str(store.root), "stats": stats, "objects": objects}

    def cache_action(self, body: dict) -> dict:
        action = str(body.get("action") or "").strip().lower()
        hash_value = str(body.get("hash") or body.get("digest") or "").strip()
        if action not in ("pin", "unpin", "delete"):
            raise LocalApiError(400, "ação inválida; use pin, unpin ou delete")
        if not hash_value:
            raise LocalApiError(400, "informe o campo 'hash'")
        store = self._store()
        try:
            if action == "pin":
                result = store.pin(hash_value)
            elif action == "unpin":
                result = store.unpin(hash_value)
            else:
                result = store.delete(
                    hash_value, force=bool(body.get("force", False))
                )
        except InvalidHashError as error:
            raise LocalApiError(400, str(error)) from error
        except ArtifactNotFoundError as error:
            raise LocalApiError(404, str(error)) from error
        except ArtifactPinnedError as error:
            raise LocalApiError(
                409,
                "objeto fixado não pode ser removido; desfixe antes ou use force=true",
            ) from error
        except ContentStoreError as error:
            raise LocalApiError(400, str(error)) from error
        return {"action": action, "result": result}

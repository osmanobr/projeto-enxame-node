import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from enxame.models import NODE_ROLES
from enxame.workspace_tools import WorkspaceError, normalize_allowed_roots

INSTALLER_VERSION = "0.1.0"
DEFAULT_ROLES = list(NODE_ROLES)


def default_install_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Enxame"
    return Path.home() / ".enxame"


def default_startup_dir() -> Path:
    app_data = os.environ.get("APPDATA")
    if app_data:
        return (
            Path(app_data)
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs"
            / "Startup"
        )
    return Path.home() / ".config" / "autostart"


def default_source_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _vbs_string(value: str) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def build_config(base: dict | None = None, **overrides) -> dict:
    config = dict(base or {})
    config["config_version"] = 1
    config.setdefault("node_id", "node-windows-1")
    config.setdefault("coordinator_url", "http://127.0.0.1:8000")
    config.setdefault("storage_path", "./storage")
    config.setdefault("network", {"download_mbps": 500, "upload_mbps": 100})
    config.setdefault("roles", list(DEFAULT_ROLES))
    config.setdefault("limits", {"max_concurrent_tasks": 1})
    config.setdefault("interval_seconds", 10)
    config.setdefault("local_api_port", 8787)
    config.setdefault("p2p_enabled", False)
    config.setdefault("p2p_bind_host", "127.0.0.1")
    config.setdefault("p2p_port", 8790)
    config.setdefault("p2p_advertise_url", "")

    if overrides.get("node_id"):
        config["node_id"] = str(overrides["node_id"]).strip()
    if overrides.get("coordinator_url"):
        config["coordinator_url"] = str(overrides["coordinator_url"]).strip().rstrip("/")
    if overrides.get("storage_path"):
        config["storage_path"] = str(overrides["storage_path"])
    if overrides.get("agent_workspace_root"):
        config["agent_workspace_root"] = str(overrides["agent_workspace_root"])
    if overrides.get("agent_allowed_roots") is not None:
        try:
            config["agent_allowed_roots"] = normalize_allowed_roots(
                overrides["agent_allowed_roots"]
            )
        except WorkspaceError as error:
            raise ValueError(str(error)) from error
    if overrides.get("roles") is not None:
        config["roles"] = list(overrides["roles"])
    if overrides.get("interval_seconds") is not None:
        config["interval_seconds"] = int(overrides["interval_seconds"])
    if overrides.get("local_api_port") is not None:
        config["local_api_port"] = int(overrides["local_api_port"])
    if overrides.get("p2p_enabled") is not None:
        config["p2p_enabled"] = bool(overrides["p2p_enabled"])
    if overrides.get("p2p_bind_host"):
        config["p2p_bind_host"] = str(overrides["p2p_bind_host"]).strip()
    if overrides.get("p2p_port") is not None:
        config["p2p_port"] = int(overrides["p2p_port"])
    if overrides.get("p2p_advertise_url") is not None:
        config["p2p_advertise_url"] = str(overrides["p2p_advertise_url"]).strip().rstrip("/")
    if overrides.get("max_concurrent_tasks") is not None:
        limits = dict(config.get("limits") or {})
        limits["max_concurrent_tasks"] = int(overrides["max_concurrent_tasks"])
        config["limits"] = limits
    network = dict(config.get("network") or {})
    if overrides.get("download_mbps") is not None:
        network["download_mbps"] = float(overrides["download_mbps"])
    if overrides.get("upload_mbps") is not None:
        network["upload_mbps"] = float(overrides["upload_mbps"])
    config["network"] = network

    _validate_config(config)
    return config


def _validate_config(config: dict) -> None:
    if not str(config.get("node_id") or "").strip():
        raise ValueError("node_id não pode ficar vazio")
    if not str(config.get("coordinator_url") or "").startswith(("http://", "https://")):
        raise ValueError("coordinator_url deve começar com http:// ou https://")
    roles = config.get("roles") or []
    invalid = [role for role in roles if role not in NODE_ROLES]
    if invalid:
        raise ValueError(f"papéis inválidos: {', '.join(invalid)}")
    if not roles:
        raise ValueError("informe pelo menos um papel")
    if int(config.get("interval_seconds", 10)) < 1:
        raise ValueError("interval_seconds deve ser pelo menos 1")
    port = int(config.get("local_api_port", 8787))
    if port < 1024 or port > 65535:
        raise ValueError("local_api_port deve estar entre 1024 e 65535")
    if not str(config.get("p2p_bind_host") or "127.0.0.1").strip():
        raise ValueError("p2p_bind_host não pode ficar vazio")
    p2p_port = int(config.get("p2p_port", 8790))
    if p2p_port < 0 or p2p_port > 65535:
        raise ValueError("p2p_port deve estar entre 0 e 65535")
    p2p_advertise_url = str(config.get("p2p_advertise_url") or "").strip()
    if p2p_advertise_url and not p2p_advertise_url.startswith(("http://", "https://")):
        raise ValueError("p2p_advertise_url deve começar com http:// ou https://")
    limits = config.get("limits") or {}
    if int(limits.get("max_concurrent_tasks", 1)) < 1:
        raise ValueError("max_concurrent_tasks deve ser pelo menos 1")
    workspace_root = config.get("agent_workspace_root")
    if workspace_root is not None and not str(workspace_root).strip():
        raise ValueError("agent_workspace_root não pode ficar vazio")
    allowed_roots = config.get("agent_allowed_roots")
    if allowed_roots is not None and not isinstance(allowed_roots, (list, tuple)):
        raise ValueError("agent_allowed_roots deve ser uma lista de pastas")
    if isinstance(allowed_roots, (list, tuple)) and any(
        not str(item).strip() for item in allowed_roots
    ):
        raise ValueError("agent_allowed_roots contém pasta vazia")


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_start_node_vbs(
    path: Path,
    *,
    python_executable: Path,
    source_root: Path,
    work_dir: Path,
    config_path: Path,
    log_file: Path,
    interval: int,
) -> None:
    command = (
        f'"{python_executable}" -m enxame.node_agent.agent '
        f'--config "{config_path}" --interval {interval} '
        f'--log-file "{log_file}"'
    )
    source_path = str(source_root / "src")
    content = "\n".join(
        [
            "Option Explicit",
            "Dim shell, env",
            "Set shell = CreateObject(\"WScript.Shell\")",
            f"shell.CurrentDirectory = {_vbs_string(str(work_dir))}",
            "Set env = shell.Environment(\"PROCESS\")",
            f"env(\"PYTHONPATH\") = {_vbs_string(source_path)} & \";\" & env(\"PYTHONPATH\")",
            f"shell.Run {_vbs_string(command)}, 0, False",
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def _write_start_node_cmd(
    path: Path,
    *,
    python_executable: Path,
    source_root: Path,
    work_dir: Path,
    config_path: Path,
    log_file: Path,
    interval: int,
) -> None:
    content = "\r\n".join(
        [
            "@echo off",
            "setlocal",
            f'cd /d "{work_dir}"',
            f'set "PYTHONPATH={source_root / "src"};%PYTHONPATH%"',
            (
                f'"{python_executable}" -m enxame.node_agent.agent '
                f'--config "{config_path}" --interval {interval} '
                f'--log-file "{log_file}"'
            ),
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def _write_startup_vbs(path: Path, launcher_vbs: Path) -> None:
    command = f'wscript.exe "{launcher_vbs}"'
    content = "\n".join(
        [
            "Option Explicit",
            f"CreateObject(\"WScript.Shell\").Run {_vbs_string(command)}, 0, False",
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def _task_create_command(task_name: str, launcher_vbs: Path) -> list[str]:
    return [
        "schtasks",
        "/Create",
        "/TN",
        task_name,
        "/TR",
        f'wscript.exe "{launcher_vbs}"',
        "/SC",
        "ONLOGON",
        "/RL",
        "LIMITED",
        "/F",
    ]


def _clear_autostart(info: dict | None) -> None:
    if not info:
        return
    if info.get("method") == "startup" and info.get("path"):
        startup_file = Path(str(info["path"]))
        if startup_file.exists():
            startup_file.unlink()
    elif info.get("method") == "task" and info.get("name"):
        subprocess.run(
            ["schtasks", "/Delete", "/TN", str(info["name"]), "/F"],
            capture_output=True,
            text=True,
            check=False,
        )


def install_node(
    install_dir: str | Path | None = None,
    *,
    source_root: str | Path | None = None,
    work_dir: str | Path | None = None,
    node_id: str | None = None,
    coordinator_url: str | None = None,
    roles: list[str] | None = None,
    max_concurrent_tasks: int | None = None,
    interval_seconds: int | None = None,
    local_api_port: int | None = None,
    p2p_enabled: bool | None = None,
    p2p_bind_host: str | None = None,
    p2p_port: int | None = None,
    p2p_advertise_url: str | None = None,
    storage_path: str | None = None,
    agent_workspace_root: str | Path | None = None,
    agent_allowed_roots: list[str] | str | None = None,
    download_mbps: float | None = None,
    upload_mbps: float | None = None,
    autostart: str = "startup",
    startup_dir: str | Path | None = None,
    startup_name: str = "EnxameNode.vbs",
    task_name: str = "EnxameNode",
    force_config: bool = False,
    python_executable: str | None = None,
) -> dict:
    install_path = Path(install_dir) if install_dir else default_install_dir()
    source_path = Path(source_root) if source_root else default_source_root()
    work_path = Path(work_dir) if work_dir else source_path
    config_dir = install_path / "config"
    logs_dir = install_path / "logs"
    config_path = config_dir / "node.json"
    log_file = logs_dir / "node-agent.log"
    launcher_vbs = install_path / "start-node.vbs"
    launcher_cmd = install_path / "start-node.cmd"
    manifest_path = install_path / "install.json"
    python_exe = Path(python_executable or sys.executable)

    if not python_exe.exists():
        raise FileNotFoundError(f"Python não encontrado: {python_exe}")
    if not (source_path / "src" / "enxame" / "node_agent" / "agent.py").exists():
        raise FileNotFoundError(
            f"Pacote Enxame não encontrado em {source_path / 'src'}"
        )

    config_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if config_path.exists() and not force_config:
        base = _load_json(config_path)
    else:
        base = _load_json(source_path / "node.example.json")
        # Instalação nova guarda o cache dentro da própria pasta instalada,
        # independente do diretório de trabalho do processo.
        base["storage_path"] = str(install_path / "storage")

    config = build_config(
        base,
        node_id=node_id,
        coordinator_url=coordinator_url,
        roles=roles,
        max_concurrent_tasks=max_concurrent_tasks,
        interval_seconds=interval_seconds,
        local_api_port=local_api_port,
        storage_path=storage_path,
        agent_workspace_root=agent_workspace_root,
        agent_allowed_roots=agent_allowed_roots,
        download_mbps=download_mbps,
        upload_mbps=upload_mbps,
        p2p_enabled=p2p_enabled,
        p2p_bind_host=p2p_bind_host,
        p2p_port=p2p_port,
        p2p_advertise_url=p2p_advertise_url,
    )
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    configured_storage = str(config.get("storage_path") or "").strip()
    if configured_storage:
        storage_candidate = Path(configured_storage).expanduser()
        if storage_candidate.is_absolute():
            storage_candidate.mkdir(parents=True, exist_ok=True)

    interval = int(config["interval_seconds"])
    _write_start_node_vbs(
        launcher_vbs,
        python_executable=python_exe,
        source_root=source_path,
        work_dir=work_path,
        config_path=config_path,
        log_file=log_file,
        interval=interval,
    )
    _write_start_node_cmd(
        launcher_cmd,
        python_executable=python_exe,
        source_root=source_path,
        work_dir=work_path,
        config_path=config_path,
        log_file=log_file,
        interval=interval,
    )

    if autostart not in ("startup", "task", "none"):
        raise ValueError("autostart deve ser startup, task ou none")
    previous_manifest = _load_json(manifest_path)
    _clear_autostart(previous_manifest.get("autostart"))

    autostart_info: dict = {"method": "none"}
    if autostart == "startup":
        startup_path = Path(startup_dir) if startup_dir else default_startup_dir()
        startup_path.mkdir(parents=True, exist_ok=True)
        startup_file = startup_path / startup_name
        _write_startup_vbs(startup_file, launcher_vbs)
        autostart_info = {"method": "startup", "path": str(startup_file)}
    elif autostart == "task":
        result = subprocess.run(
            _task_create_command(task_name, launcher_vbs),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(f"não foi possível criar a tarefa agendada: {message}")
        autostart_info = {"method": "task", "name": task_name}

    manifest = {
        "installer_version": INSTALLER_VERSION,
        "config_version": config["config_version"],
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "install_dir": str(install_path),
        "source_root": str(source_path),
        "work_dir": str(work_path),
        "python_executable": str(python_exe),
        "config_path": str(config_path),
        "storage_path": configured_storage,
        "agent_workspace_root": config.get("agent_workspace_root"),
        "agent_allowed_roots": list(config.get("agent_allowed_roots") or []),
        "log_file": str(log_file),
        "worker_log_file": str(log_file.with_name("workers.log")),
        "launcher_vbs": str(launcher_vbs),
        "launcher_cmd": str(launcher_cmd),
        "interval_seconds": interval,
        "local_api_port": int(config["local_api_port"]),
        "local_panel_url": f"http://127.0.0.1:{int(config['local_api_port'])}/",
        "p2p_enabled": bool(config.get("p2p_enabled")),
        "p2p_bind_host": config.get("p2p_bind_host"),
        "p2p_port": int(config.get("p2p_port", 8790)),
        "p2p_advertise_url": config.get("p2p_advertise_url") or None,
        "autostart": autostart_info,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _stop_installed_processes(config_path: str) -> list[int]:
    try:
        import psutil
    except Exception:
        return []
    targets = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = " ".join(process.info.get("cmdline") or [])
        except Exception:
            continue
        if config_path in cmdline and "enxame.node_agent" in cmdline:
            targets.append(process)
    stopped = []
    for process in targets:
        try:
            stopped.append(process.pid)
        except Exception:
            pass
        try:
            process.terminate()
        except Exception:
            pass
    if targets:
        try:
            psutil.wait_procs(targets, timeout=5)
        except Exception:
            pass
    return stopped


def uninstall_node(
    install_dir: str | Path | None = None,
    *,
    stop: bool = True,
    remove_files: bool = True,
) -> dict:
    install_path = Path(install_dir) if install_dir else default_install_dir()
    if install_path == Path(install_path.anchor):
        raise ValueError("recusando remover a raiz do disco")
    manifest_path = install_path / "install.json"
    manifest = _load_json(manifest_path)
    config_path = manifest.get("config_path") or str(install_path / "config" / "node.json")

    stopped = _stop_installed_processes(str(config_path)) if stop else []
    removed_autostart = None
    autostart = manifest.get("autostart") or {}
    if autostart.get("method") == "startup" and autostart.get("path"):
        startup_file = Path(autostart["path"])
        if startup_file.exists():
            startup_file.unlink()
            removed_autostart = str(startup_file)
    elif autostart.get("method") == "task" and autostart.get("name"):
        result = subprocess.run(
            ["schtasks", "/Delete", "/TN", str(autostart["name"]), "/F"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            removed_autostart = f"task:{autostart['name']}"

    files_removed = not install_path.exists()
    if remove_files and install_path.exists():
        shutil.rmtree(install_path, ignore_errors=True)
        files_removed = not install_path.exists()
    return {
        "install_dir": str(install_path),
        "stopped_pids": stopped,
        "removed_autostart": removed_autostart,
        "files_removed": files_removed,
    }

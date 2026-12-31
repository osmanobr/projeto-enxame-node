import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from enxame.models import NODE_ROLES
from enxame.node_agent.install import install_node


def parse_roles(value: str) -> list[str]:
    roles = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [role for role in roles if role not in NODE_ROLES]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"papéis inválidos: {', '.join(invalid)}; use {', '.join(NODE_ROLES)}"
        )
    return roles


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Instala o serviço local do nó Enxame (sem Docker, sem administrador)."
    )
    parser.add_argument("--install-dir", default=None)
    parser.add_argument("--source-root", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--node-id", default=None)
    parser.add_argument("--coordinator-url", default=None)
    parser.add_argument("--roles", type=parse_roles, default=None)
    parser.add_argument("--max-concurrent-tasks", type=int, default=None)
    parser.add_argument("--interval", type=int, default=None)
    parser.add_argument(
        "--local-port",
        dest="local_api_port",
        type=int,
        default=None,
        help="Porta do painel/API local em 127.0.0.1 (padrão: 8787)",
    )
    parser.add_argument("--storage-path", default=None)
    parser.add_argument(
        "--p2p-enabled",
        action="store_true",
        default=None,
        help="Ativa o servidor P2P do nó (transferência direta de blocos entre pares)",
    )
    parser.add_argument(
        "--p2p-bind-host",
        default=None,
        help="Endereço de escuta P2P (padrão: 127.0.0.1; use 0.0.0.0 para LAN)",
    )
    parser.add_argument(
        "--p2p-port",
        type=int,
        default=None,
        help="Porta P2P (padrão: 8790)",
    )
    parser.add_argument(
        "--p2p-advertise-url",
        default=None,
        help="URL P2P anunciada ao coordenador (ex.: http://192.168.1.10:8790)",
    )
    parser.add_argument(
        "--agent-workspace-root",
        default=None,
        help="Pasta base dos workspaces padrão do agente (padrão: agent_workspaces)",
    )
    parser.add_argument(
        "--agent-allowed-root",
        dest="agent_allowed_roots",
        action="append",
        default=None,
        help="Pasta adicional permitida para workspace_path (pode repetir)",
    )
    parser.add_argument("--download-mbps", type=float, default=None)
    parser.add_argument("--upload-mbps", type=float, default=None)
    parser.add_argument(
        "--autostart",
        choices=("startup", "task", "none"),
        default="startup",
        help="startup = pasta Iniciar do Windows (padrão, sem administrador); task = Agendador de Tarefas; none = manual",
    )
    parser.add_argument("--startup-dir", default=None)
    parser.add_argument("--startup-name", default="EnxameNode.vbs")
    parser.add_argument("--task-name", default="EnxameNode")
    parser.add_argument("--force-config", action="store_true")
    args = parser.parse_args()

    try:
        manifest = install_node(
            install_dir=args.install_dir or None,
            source_root=args.source_root or None,
            work_dir=args.work_dir or None,
            node_id=args.node_id,
            coordinator_url=args.coordinator_url,
            roles=args.roles,
            max_concurrent_tasks=args.max_concurrent_tasks,
            interval_seconds=args.interval,
            local_api_port=args.local_api_port,
            p2p_enabled=args.p2p_enabled,
            p2p_bind_host=args.p2p_bind_host,
            p2p_port=args.p2p_port,
            p2p_advertise_url=args.p2p_advertise_url,
            storage_path=args.storage_path,
            agent_workspace_root=args.agent_workspace_root,
            agent_allowed_roots=args.agent_allowed_roots,
            download_mbps=args.download_mbps,
            upload_mbps=args.upload_mbps,
            autostart=args.autostart,
            startup_dir=args.startup_dir,
            startup_name=args.startup_name,
            task_name=args.task_name,
            force_config=args.force_config,
        )
    except Exception as error:
        print(f"Falha ao instalar o nó: {error}")
        return 1

    autostart = manifest.get("autostart", {})
    if autostart.get("method") == "startup":
        auto_text = f"início automático ao entrar no Windows via {autostart.get('path')}"
    elif autostart.get("method") == "task":
        auto_text = f"tarefa agendada {autostart.get('name')}"
    else:
        auto_text = "início manual (autostart desativado)"
    print("Nó Enxame instalado com sucesso.")
    print(f"  Pasta:      {manifest['install_dir']}")
    print(f"  Config:     {manifest['config_path']}")
    if manifest.get("storage_path"):
        print(f"  Cache:      {manifest['storage_path']}")
    if manifest.get("agent_workspace_root"):
        print(f"  Workspace:  {manifest['agent_workspace_root']}")
    if manifest.get("agent_allowed_roots"):
        print(
            "  Permitidas: "
            + "; ".join(str(item) for item in manifest["agent_allowed_roots"])
        )
    print(f"  Logs:       {manifest['log_file']}")
    if manifest.get("local_panel_url"):
        print(f"  Painel:     {manifest['local_panel_url']}")
    if manifest.get("p2p_enabled"):
        print(
            "  P2P:        "
            f"{manifest.get('p2p_bind_host')}:{manifest.get('p2p_port')}"
            + (
                f" (anúncio: {manifest.get('p2p_advertise_url')})"
                if manifest.get("p2p_advertise_url")
                else ""
            )
        )
    print(f"  Início:     {auto_text}")
    print(f"  Testar agora (com janela): {manifest['launcher_cmd']}")
    print(f"  Testar agora (em segundo plano): wscript \"{manifest['launcher_vbs']}\"")
    print("  Para remover depois: uninstall-node.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

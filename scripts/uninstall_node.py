import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from enxame.node_agent.install import uninstall_node


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove o serviço local do nó Enxame.")
    parser.add_argument("--install-dir", default=None)
    parser.add_argument("--keep-files", action="store_true")
    parser.add_argument("--no-stop", action="store_true")
    args = parser.parse_args()

    try:
        result = uninstall_node(
            install_dir=args.install_dir or None,
            stop=not args.no_stop,
            remove_files=not args.keep_files,
        )
    except Exception as error:
        print(f"Falha ao remover o nó: {error}")
        return 1

    print("Remoção do nó concluída.")
    print(f"  Pasta: {result['install_dir']}")
    if result["stopped_pids"]:
        print(f"  Processos encerrados: {', '.join(str(pid) for pid in result['stopped_pids'])}")
    if result["removed_autostart"]:
        print(f"  Início automático removido: {result['removed_autostart']}")
    if result["files_removed"]:
        print("  Arquivos removidos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Ferramentas de workspace usadas pelo piloto e pelo runtime de agente do nó.

O confinamento é de caminho e de processo (subprocesso com cwd no workspace e
ambiente mínimo). Não é um sandbox de sistema operacional contra código hostil.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


class WorkspaceError(ValueError):
    """Caminho ou operação inválida dentro do workspace."""


def normalize_workspace_name(value: Any) -> str:
    """Reduz um nome de workspace a um identificador seguro de pasta."""

    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(value or "default"))[:80].strip("._")
    return safe or "default"


def normalize_allowed_roots(value: Any) -> list[str]:
    """Normaliza ``agent_allowed_roots`` (lista ou texto separado por ``os.pathsep``)."""

    if value is None:
        return []
    if isinstance(value, (str, Path)):
        raw_items = str(value).split(os.pathsep)
    elif isinstance(value, (list, tuple, set)):
        raw_items = [str(item) for item in value if item is not None]
    else:
        raise WorkspaceError("agent_allowed_roots deve ser uma lista de pastas")
    result: list[str] = []
    for raw in raw_items:
        text = str(raw).strip()
        if text:
            result.append(text)
    return result


def path_is_within(path: str | Path, root: str | Path) -> bool:
    """Verifica se ``path`` está dentro de ``root`` (incluindo o próprio root)."""

    try:
        candidate = os.path.normcase(os.path.abspath(str(path)))
        base = os.path.normcase(os.path.abspath(str(root)))
        return os.path.commonpath([candidate, base]) == base
    except (OSError, ValueError):
        return False


def _resolve_directory(
    value: str | Path,
    *,
    base_dir: Path,
    label: str,
) -> Path:
    raw = str(value).strip()
    if not raw or "\x00" in raw:
        raise WorkspaceError(f"{label} inválido")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    try:
        path = path.resolve()
    except OSError as exc:
        raise WorkspaceError(f"não foi possível resolver {label}: {exc}") from exc
    if path.exists() and not path.is_dir():
        raise WorkspaceError(f"{label} não é uma pasta: {path}")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkspaceError(f"não foi possível preparar {label}: {exc}") from exc
    return path


def resolve_workspace_roots(
    workspace_root: str | Path | None,
    allowed_roots: Any = None,
    *,
    base_dir: str | Path | None = None,
) -> list[Path]:
    """Retorna a raiz padrão seguida das raízes permitidas adicionais.

    A raiz padrão abriga workspaces nomeados por conversa/tarefa. As raízes
    adicionais só podem ser usadas quando o pedido informa ``workspace_path``.
    """

    base = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path.cwd().resolve()
    )
    root = _resolve_directory(
        workspace_root or "agent_workspaces",
        base_dir=base,
        label="workspace root",
    )
    roots = [root]
    for item in normalize_allowed_roots(allowed_roots):
        candidate = _resolve_directory(item, base_dir=base, label="raiz permitida")
        if not any(candidate == existing for existing in roots):
            roots.append(candidate)
    return roots


def resolve_workspace_directory(
    workspace_root: str | Path | None,
    *,
    workspace_name: Any = None,
    workspace_path: Any = None,
    allowed_roots: Any = None,
    base_dir: str | Path | None = None,
) -> tuple[Path, str]:
    """Seleciona a pasta do workspace respeitando as raízes permitidas do nó.

    Sem ``workspace_path``, mantém o comportamento antigo:
    ``workspace_root/<workspace_name>``. Com ``workspace_path``, aceita um
    caminho absoluto (ou relativo à raiz padrão) que esteja dentro de uma das
    raízes permitidas. Caminhos fora delas são recusados.
    """

    roots = resolve_workspace_roots(
        workspace_root, allowed_roots, base_dir=base_dir
    )
    base_root = roots[0]
    if workspace_path is not None:
        if not isinstance(workspace_path, (str, Path)):
            raise WorkspaceError("workspace_path deve ser um caminho em texto")
        raw_path = str(workspace_path).strip()
    else:
        raw_path = ""
    if raw_path:
        if "\x00" in raw_path:
            raise WorkspaceError("workspace_path inválido")
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = base_root / candidate
        try:
            candidate = candidate.resolve()
        except OSError as exc:
            raise WorkspaceError(
                f"não foi possível resolver workspace_path: {exc}"
            ) from exc
        if not any(path_is_within(candidate, root) for root in roots):
            raise WorkspaceError(
                "workspace fora das raízes permitidas; configure "
                "agent_allowed_roots no nó para autorizar esta pasta"
            )
        if candidate.exists() and not candidate.is_dir():
            raise WorkspaceError(f"workspace_path não é uma pasta: {candidate}")
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise WorkspaceError(
                f"não foi possível preparar workspace_path: {exc}"
            ) from exc
        return candidate, normalize_workspace_name(candidate.name or "workspace")

    name = normalize_workspace_name(workspace_name or "default")
    candidate = (base_root / name).resolve()
    if not path_is_within(candidate, base_root) or candidate == base_root:
        raise WorkspaceError("workspace fora do diretório permitido")
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkspaceError(
            f"não foi possível preparar workspace: {exc}"
        ) from exc
    return candidate, name


AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Cria ou sobrescreve um arquivo de texto dentro do workspace do agente.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Caminho relativo dentro do workspace (ex: app.py)",
                    },
                    "content": {"type": "string", "description": "Conteúdo do arquivo"},
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Lê um arquivo de texto dentro do workspace do agente.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Caminho relativo"},
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "Lista os arquivos existentes no workspace do agente.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Executa um trecho Python no workspace e devolve a saída.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Código Python"},
                },
                "required": ["code"],
            },
        },
    },
]


class WorkspaceToolbox:
    """Operações de arquivo e Python confinadas a um diretório de workspace."""

    def __init__(
        self,
        root: str | Path,
        *,
        allow_nested: bool = True,
        strip_to_basename: bool = False,
        python_timeout: int = 10,
        max_file_bytes: int = 1_000_000,
        max_read_chars: int = 8000,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.allow_nested = allow_nested
        self.strip_to_basename = strip_to_basename
        self.python_timeout = int(python_timeout)
        self.max_file_bytes = int(max_file_bytes)
        self.max_read_chars = int(max_read_chars)

    def _resolve(self, filename: Any) -> Path:
        raw = str(filename or "").strip()
        if not raw or "\x00" in raw:
            raise WorkspaceError("nome de arquivo obrigatório")
        if self.strip_to_basename:
            # Compatibilidade com o piloto do coordenador: usa só o nome-base.
            safe_name = Path(raw.replace("\\", "/")).name
            if not safe_name or safe_name in (".", ".."):
                raise WorkspaceError("nome de arquivo inválido")
            parts = [safe_name]
        else:
            if raw.startswith(("/", "\\")):
                raise WorkspaceError("caminho absoluto não é permitido")
            path = Path(raw)
            if path.is_absolute() or path.drive or path.anchor:
                raise WorkspaceError("caminho absoluto não é permitido")
            parts = [part for part in re.split(r"[\\/]+", raw) if part not in ("", ".")]
            if not parts:
                raise WorkspaceError("nome de arquivo obrigatório")
            if any(part == ".." for part in parts):
                raise WorkspaceError("caminho com '..' não é permitido")
            if not self.allow_nested and len(parts) != 1:
                raise WorkspaceError("somente nome-base de arquivo é permitido")
        candidate = self.root.joinpath(*parts).resolve()
        if not path_is_within(candidate, self.root):
            raise WorkspaceError("caminho fora do workspace")
        if candidate == self.root:
            raise WorkspaceError("nome de arquivo inválido")
        return candidate

    def write_file(self, filename: Any, content: Any) -> str:
        path = self._resolve(filename)
        text = "" if content is None else str(content)
        data = text.encode("utf-8")
        if len(data) > self.max_file_bytes:
            return f"erro: arquivo maior que {self.max_file_bytes} bytes"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return f"arquivo criado: {path}"
        except OSError as exc:
            return f"erro ao criar arquivo: {exc}"

    def read_file(self, filename: Any) -> str:
        path = self._resolve(filename)
        if not path.exists() or not path.is_file():
            return "erro: arquivo não encontrado"
        try:
            return path.read_text(encoding="utf-8", errors="replace")[: self.max_read_chars]
        except OSError as exc:
            return f"erro ao ler arquivo: {exc}"

    def list_files(self, limit: int = 200) -> str:
        files: list[str] = []
        try:
            for path in sorted(self.root.rglob("*")):
                if path.is_file():
                    files.append(path.relative_to(self.root).as_posix())
                    if len(files) >= limit:
                        break
        except OSError as exc:
            return f"erro ao listar arquivos: {exc}"
        return ", ".join(files) if files else "(workspace vazio)"

    def _safe_env(self) -> dict[str, str]:
        allowed = {
            "PATH",
            "PATHEXT",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "LANG",
            "LC_ALL",
            "PYTHONIOENCODING",
        }
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in allowed
        }
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def run_python(self, code: Any) -> str:
        source = str(code or "").strip()
        if not source:
            return "erro: código obrigatório"
        stripped = source.strip()
        first_word = stripped.split(None, 1)[0].lower() if stripped else ""
        statement_starts = {
            "raise", "import", "from", "def", "class", "for", "while", "if",
            "with", "try", "return", "print", "del", "assert", "pass", "break",
            "continue", "global", "nonlocal", "async", "await", "lambda",
        }
        if (
            "\n" not in stripped
            and "print" not in stripped
            and "import" not in stripped
            and "=" not in stripped
            and first_word not in statement_starts
        ):
            source = f"print({stripped})"
        try:
            result = subprocess.run(
                [sys.executable, "-c", source],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.python_timeout,
                cwd=str(self.root),
                env=self._safe_env(),
            )
        except subprocess.TimeoutExpired:
            return f"erro: timeout na execução ({self.python_timeout}s)"
        except OSError as exc:
            return f"erro ao executar: {exc}"
        output = result.stdout[:4000]
        if result.stderr:
            output += "\nSTDERR: " + result.stderr[:2000]
        if result.returncode != 0:
            output += f"\n(código de saída: {result.returncode})"
        return output or "(sem saída)"

    def execute_tool(self, tool_name: str, tool_input: dict[str, Any] | None) -> str:
        args = tool_input if isinstance(tool_input, dict) else {}
        try:
            if tool_name == "write_file":
                return self.write_file(args.get("filename", ""), args.get("content", ""))
            if tool_name == "read_file":
                return self.read_file(args.get("filename", ""))
            if tool_name == "list_files":
                return self.list_files()
            if tool_name == "run_python":
                return self.run_python(args.get("code", ""))
        except WorkspaceError as exc:
            return f"erro: {exc}"
        return "tool not found"

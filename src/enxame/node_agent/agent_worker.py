"""Runtime de agente de IA do nó, executado em subprocesso por tarefa.

Cada tarefa recebe um workspace próprio sob ``--workspace-root`` ou um caminho
``workspace_path`` dentro das raízes permitidas (``--allowed-root``) e só pode
usar as ferramentas registradas (``write_file``, ``read_file``, ``list_files``,
``run_python``). O confinamento é de caminho/processo, não um sandbox de SO.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from enxame.ollama_adapter import OllamaAdapter
from enxame.workspace_tools import (
    AGENT_TOOLS,
    WorkspaceToolbox,
    resolve_workspace_directory,
)


def _normalize_tool_call(call: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(call, dict):
        return None
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    name = str(function.get("name") or "").strip()
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    if not name:
        return None
    return name, arguments


def _workspace_files(workspace: Path) -> list[str]:
    files: list[str] = []
    for path in sorted(workspace.rglob("*")):
        if path.is_file():
            files.append(path.relative_to(workspace).as_posix())
            if len(files) >= 200:
                break
    return files


def _build_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    system = payload.get("system") or payload.get("system_prompt")
    if not system:
        system = (
            "Você é um agente de programação do Projeto Enxame. "
            "Trabalhe somente dentro do workspace da tarefa usando as ferramentas "
            "disponíveis para ler, criar e listar arquivos e executar Python. "
            "Para criar ou sobrescrever um arquivo, chame a ferramenta write_file "
            "com 'filename' e 'content'. Nunca afirme que criou, alterou ou leu um "
            "arquivo sem ter chamado a ferramenta correspondente. "
            "Depois de usar uma ferramenta, responda em português de forma curta "
            "e baseada no resultado real, sem repetir JSON de ferramenta."
        )
    messages.append({"role": "system", "content": str(system)})
    history = payload.get("history")
    if isinstance(history, list):
        for item in history[-8:]:
            if (
                isinstance(item, dict)
                and item.get("role") in ("user", "assistant")
                and item.get("content")
            ):
                messages.append(
                    {"role": item["role"], "content": str(item["content"])}
                )
    raw_messages = payload.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        for item in raw_messages:
            if isinstance(item, dict) and item.get("content"):
                messages.append(
                    {
                        "role": str(item.get("role") or "user"),
                        "content": str(item["content"]),
                    }
                )
    else:
        message = payload.get("message") or payload.get("prompt")
        if not message:
            raise ValueError("pedido de agente exige 'message', 'prompt' ou 'messages'")
        messages.append({"role": "user", "content": str(message)})
    return messages


def _looks_like_action_request(payload: dict[str, Any]) -> bool:
    parts: list[str] = []
    for key in ("message", "prompt"):
        value = payload.get(key)
        if value:
            parts.append(str(value))
    raw_messages = payload.get("messages")
    if isinstance(raw_messages, list):
        for item in raw_messages:
            if isinstance(item, dict) and item.get("content"):
                parts.append(str(item["content"]))
    text = "\n".join(parts).lower()
    keywords = (
        "crie", "criar", "cria", "escreva", "escrever", "grave", "gravar",
        "salve", "salvar", "edite", "editar", "altere", "alterar", "modifique",
        "modificar", "gere", "gerar", "leia", "ler", "listar", "liste", "abra",
        "abrir", "execute", "executar", "rode", "rodar", "write", "create",
        "save", "edit", "modify", "generate", "read", "list", "run", "file",
        "arquivo", "script", "programa", "código", "codigo", ".php", ".py",
        ".html", ".js", ".txt",
    )
    return any(keyword in text for keyword in keywords)


def run_agent_request(
    payload: dict[str, Any],
    workspace_root: str | Path,
    *,
    allowed_roots: list[str | Path] | str | None = None,
    adapter: Any | None = None,
    host: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    requested_name = (
        payload.get("workspace_name")
        or payload.get("conversation_id")
        or payload.get("project_id")
        or payload.get("task_id")
        or "default"
    )
    workspace, workspace_name = resolve_workspace_directory(
        workspace_root,
        workspace_name=requested_name,
        workspace_path=payload.get("workspace_path"),
        allowed_roots=allowed_roots,
    )
    toolbox = WorkspaceToolbox(
        workspace,
        allow_nested=True,
        strip_to_basename=False,
        python_timeout=int(payload.get("python_timeout", 10)),
    )

    selected_model = str(
        payload.get("model")
        or model
        or os.environ.get("ENXAME_OLLAMA_MODEL")
        or "qwen2.5-coder:1.5b"
    )
    selected_host = str(
        payload.get("host")
        or host
        or os.environ.get("ENXAME_OLLAMA_HOST")
        or "http://127.0.0.1:11434"
    )
    selected_adapter = adapter or OllamaAdapter(
        host=selected_host, model=selected_model
    )
    messages = _build_messages(payload)
    try:
        max_cycles = int(payload.get("max_cycles", 6))
    except (TypeError, ValueError):
        max_cycles = 6
    max_cycles = max(1, min(12, max_cycles))
    try:
        max_tool_calls = int(payload.get("max_tool_calls", 3))
    except (TypeError, ValueError):
        max_tool_calls = 3
    max_tool_calls = max(1, min(6, max_tool_calls))

    steps: list[dict[str, Any]] = []
    answer = ""
    last_observation = ""
    last_signature: str | None = None
    tool_enabled = bool(payload.get("enable_tools", True))
    tool_calls_executed = 0
    cycles_used = 0
    last_metrics: dict[str, Any] = {}
    action_request = _looks_like_action_request(payload)
    hallucination_nudge_used = False

    for cycle in range(1, max_cycles + 1):
        cycles_used = cycle
        generated = selected_adapter.generate_detailed(
            messages, tools=AGENT_TOOLS if tool_enabled else None
        )
        if isinstance(generated, str):
            result: dict[str, Any] = {
                "content": generated,
                "tool_calls": None,
                "metrics": {},
            }
        else:
            result = dict(generated)
        metrics = result.get("metrics")
        if isinstance(metrics, dict) and metrics:
            last_metrics = metrics
        raw_calls = result.get("tool_calls")
        normalized_calls = []
        if tool_enabled and isinstance(raw_calls, list):
            for raw_call in raw_calls:
                normalized = _normalize_tool_call(raw_call)
                if normalized:
                    normalized_calls.append(normalized)

        if normalized_calls:
            assistant_tool_calls = [
                {
                    "function": {"name": name, "arguments": arguments},
                }
                for name, arguments in normalized_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": str(result.get("content") or ""),
                    "tool_calls": assistant_tool_calls,
                }
            )
            repeated = False
            for name, arguments in normalized_calls[:3]:
                signature = json.dumps(
                    [name, arguments], ensure_ascii=False, sort_keys=True
                )
                if signature == last_signature:
                    repeated = True
                    break
                observation = toolbox.execute_tool(name, arguments)
                last_signature = signature
                last_observation = observation
                tool_calls_executed += 1
                steps.append(
                    {
                        "cycle": cycle,
                        "tool_name": name,
                        "tool_input": arguments,
                        "observation": observation[:4000],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": observation,
                    }
                )
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            f"Resultado real da ferramenta {name}: {observation}\n"
                            "Use esse resultado para responder ao usuário em "
                            "português, de forma curta, sem repetir JSON de ferramenta."
                        ),
                    }
                )
            if repeated:
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "A mesma ferramenta já foi executada com os mesmos "
                            "argumentos. Não repita a chamada; responda usando o "
                            "resultado real já disponível."
                        ),
                    }
                )
                tool_enabled = False
            elif tool_calls_executed >= max_tool_calls:
                tool_enabled = False
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Limite de chamadas de ferramenta atingido. Responda "
                            "ao usuário usando as observações reais sem chamar "
                            "outra ferramenta."
                        ),
                    }
                )
            continue

        content = str(result.get("content") or "").strip()
        if content:
            if (
                tool_enabled
                and action_request
                and tool_calls_executed == 0
                and not hallucination_nudge_used
                and cycle < max_cycles
            ):
                # O modelo tentou responder sem executar ferramenta alguma.
                # Pede uma segunda chance explícita antes de aceitar a resposta,
                # para não confirmar uma ação que não aconteceu no workspace.
                hallucination_nudge_used = True
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Você ainda não executou nenhuma ferramenta. "
                            "Se a tarefa pede criar, ler, listar ou executar algo "
                            "no workspace, chame agora a ferramenta apropriada "
                            "com os argumentos completos. Não diga que criou ou "
                            "alterou um arquivo sem ter chamado a ferramenta."
                        ),
                    }
                )
                continue
            answer = content
            break
        if not tool_enabled:
            break
        # resposta vazia sem ferramenta: pede uma resposta final curta
        messages.append(
            {
                "role": "system",
                "content": "Responda ao usuário em português de forma curta e útil.",
            }
        )

    if not answer:
        if last_observation:
            answer = f"Resultado da ferramenta: {last_observation}"
        else:
            answer = "Não foi possível obter resposta do modelo local."
    if answer.strip().startswith("Chamando ") and last_observation:
        answer = f"Resultado da ferramenta: {last_observation}"

    return {
        "ok": True,
        "answer": answer,
        "steps": steps,
        "cycles": cycles_used,
        "workspace": str(workspace),
        "workspace_name": workspace_name,
        "files": _workspace_files(workspace),
        "model": selected_model,
        "backend": "ollama",
        "metrics": last_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Worker de agente do nó Enxame")
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--workspace-root", required=True)
    parser.add_argument(
        "--allowed-root",
        action="append",
        default=[],
        help="Raiz adicional permitida para workspace_path (pode repetir)",
    )
    args = parser.parse_args(argv)
    request_path = Path(args.request)
    result_path = Path(args.result)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("pedido de agente deve ser um objeto JSON")
        result = run_agent_request(
            payload,
            args.workspace_root,
            allowed_roots=args.allowed_root or None,
        )
        result_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        error_payload = {
            "ok": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(limit=5),
            },
        }
        try:
            result_path.write_text(
                json.dumps(error_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        print(f"erro no agente: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

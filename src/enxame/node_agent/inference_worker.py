"""Worker de inferência do nó (subprocesso isolado).

Uso:
    python -m enxame.node_agent.inference_worker \
        --request req.json --result res.json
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


def run_inference_request(
    payload: dict[str, Any],
    *,
    adapter: Any | None = None,
    host: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Executa uma requisição de inferência e devolve o dicionário de resultado."""
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        prompt = payload.get("prompt") or payload.get("message")
        if not prompt:
            raise ValueError("payload de inferência exige 'messages' ou 'prompt'")
        messages = [{"role": "user", "content": str(prompt)}]
    system = payload.get("system")
    if system:
        messages = [{"role": "system", "content": str(system)}] + [
            dict(message) for message in messages
        ]
    selected_model = str(payload.get("model") or model or os.environ.get("ENXAME_OLLAMA_MODEL") or "qwen2.5-coder:1.5b")
    selected_host = str(payload.get("host") or host or os.environ.get("ENXAME_OLLAMA_HOST") or "http://127.0.0.1:11434")
    selected_adapter = adapter or OllamaAdapter(host=selected_host, model=selected_model)
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else None
    if hasattr(selected_adapter, "generate_detailed"):
        generated = selected_adapter.generate_detailed(messages, tools=tools)
    else:
        generated = selected_adapter.generate(messages, tools=tools)
    if isinstance(generated, str):
        content = generated
        tool_calls = None
        metrics: dict[str, Any] = {}
    else:
        generated = dict(generated)
        content = str(generated.get("content") or "")
        tool_calls = generated.get("tool_calls")
        metrics = generated.get("metrics") if isinstance(generated.get("metrics"), dict) else {}
    return {
        "ok": True,
        "content": content,
        "tool_calls": tool_calls,
        "metrics": metrics,
        "model": selected_model,
        "backend": "ollama",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Worker de inferência do nó Enxame")
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    request_path = Path(args.request)
    result_path = Path(args.result)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("pedido de inferência deve ser um objeto JSON")
        result = run_inference_request(payload)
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
        print(f"erro na inferência: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

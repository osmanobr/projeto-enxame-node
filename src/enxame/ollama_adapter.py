import json
import logging
from typing import Any

import httpx

from enxame.model_config import model_config

logger = logging.getLogger("enxame.ollama")

_DEFAULT_TIMEOUT = model_config.ollama_timeout


def _extract_metrics(data: dict[str, Any]) -> dict[str, Any]:
    """Extrai métricas de tempo/tokens retornadas pelo Ollama."""
    metrics: dict[str, Any] = {}

    def _ns_to_ms(value: Any) -> float | None:
        try:
            return round(float(value) / 1_000_000, 3)
        except (TypeError, ValueError):
            return None

    total_ms = _ns_to_ms(data.get("total_duration"))
    eval_ms = _ns_to_ms(data.get("eval_duration"))
    load_ms = _ns_to_ms(data.get("load_duration"))
    prompt_ms = _ns_to_ms(data.get("prompt_eval_duration"))
    if total_ms is not None:
        metrics["total_ms"] = total_ms
    if load_ms is not None:
        metrics["load_ms"] = load_ms
    if prompt_ms is not None:
        metrics["prompt_eval_ms"] = prompt_ms
    eval_tokens = data.get("eval_count")
    if isinstance(eval_tokens, (int, float)):
        metrics["output_tokens"] = int(eval_tokens)
    prompt_tokens = data.get("prompt_eval_count")
    if isinstance(prompt_tokens, (int, float)):
        metrics["prompt_tokens"] = int(prompt_tokens)
    if isinstance(eval_tokens, (int, float)) and isinstance(data.get("eval_duration"), (int, float)):
        seconds = float(data["eval_duration"]) / 1_000_000_000
        metrics["tokens_per_second"] = round(float(eval_tokens) / seconds, 3) if seconds > 0 else None
    if data.get("done_reason"):
        metrics["done_reason"] = str(data["done_reason"])
    return metrics


class OllamaAdapter:
    """Adaptador para o backend Ollama via API HTTP nativa."""

    def __init__(self, host: str | None = None, model: str | None = None, timeout: float | None = None) -> None:
        self.host = (host or model_config.ollama_host).rstrip("/")
        self.model = model or model_config.ollama_model
        self.timeout = timeout or _DEFAULT_TIMEOUT

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.host}/api/tags", timeout=5.0)
            if resp.status_code != 200:
                return False
            data = resp.json()
            models = data.get("models", [])
            return any(m.get("name") == self.model for m in models)
        except Exception:
            return False

    def health(self) -> dict[str, Any]:
        available = self.is_available()
        return {
            "available": available,
            "model": self.model,
            "origin": "local",
            "backend": "ollama",
            "host": self.host,
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
        tools: list[dict] | None = None,
    ) -> str | dict:
        result = self.generate_detailed(messages, stream=stream, tools=tools)
        if tools and result.get("tool_calls"):
            return {
                "tool_calls": result["tool_calls"],
                "content": result.get("content", ""),
            }
        return result.get("content", "")

    def generate_detailed(
        self,
        messages: list[dict[str, Any]],
        stream: bool = False,
        tools: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Gera resposta e devolve ``content``, ``tool_calls`` e métricas reais."""
        if not messages:
            raise ValueError("prompt vazio")
        last_message = messages[-1].get("content", "")
        if not last_message.strip() and messages[-1].get("role") == "user":
            raise ValueError("prompt vazio")

        if tools:
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": stream,
                "tools": tools,
            }
            endpoint = f"{self.host}/api/chat"
        else:
            payload = {
                "model": self.model,
                "prompt": self._format_prompt(messages),
                "stream": stream,
            }
            endpoint = f"{self.host}/api/generate"

        try:
            resp = httpx.post(endpoint, json=payload, timeout=self.timeout)
        except httpx.TimeoutException:
            raise RuntimeError("timeout ao consultar Ollama")
        except httpx.ConnectError:
            raise RuntimeError("Ollama indisponível")
        except Exception:
            logger.exception("erro ao consultar Ollama")
            raise RuntimeError("Ollama indisponível")

        if resp.status_code != 200:
            raise RuntimeError("Ollama indisponível")

        try:
            data = resp.json()
        except Exception:
            raise RuntimeError("resposta incompleta do Ollama")

        if "error" in data:
            raise RuntimeError("Ollama indisponível")

        metrics = _extract_metrics(data)

        if tools:
            msg = data.get("message", {})
            tool_calls = msg.get("tool_calls")
            content = msg.get("content", "")
            if tool_calls:
                return {
                    "content": content,
                    "tool_calls": tool_calls,
                    "metrics": metrics,
                }
            # Fallback: parse tool call from content text (model didn't use structured format)
            text = content.strip() if isinstance(content, str) else ""
            if text.startswith("```"):
                # Remove markdown code fences
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
                text = text.strip()
            if text.startswith("{"):
                parsed = None
                for suffix in ("", "}", "}}"):
                    try:
                        candidate = json.loads(text + suffix)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
                    if isinstance(candidate, dict):
                        parsed = candidate
                        break
                try:
                    if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                        args = parsed["arguments"]
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = {}
                        if isinstance(args, dict):
                            normalized = {}
                            for k, v in args.items():
                                if isinstance(v, dict):
                                    if "value" in v:
                                        normalized[k] = v["value"]
                                    elif "description" in v:
                                        # Model returned schema instead of value, skip
                                        continue
                                    else:
                                        normalized[k] = v
                                else:
                                    normalized[k] = v
                            name = parsed["name"]
                            if isinstance(name, str) and name.strip():
                                return {
                                    "tool_calls": [
                                        {
                                            "function": {
                                                "name": name.strip(),
                                                "arguments": normalized,
                                            }
                                        }
                                    ],
                                    "content": "",
                                    "metrics": metrics,
                                }
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
            if not isinstance(content, str):
                raise RuntimeError("resposta incompleta do Ollama")
            available_names = set()
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                name = function.get("name") if isinstance(function, dict) else None
                if isinstance(name, str) and name.strip():
                    available_names.add(name.strip())
            plain_name = text.strip().strip("`\"'").rstrip(".").strip()
            if plain_name in available_names:
                return {
                    "tool_calls": [
                        {
                            "function": {
                                "name": plain_name,
                                "arguments": {},
                            }
                        }
                    ],
                    "content": "",
                    "metrics": metrics,
                }
            return {"content": content.strip(), "tool_calls": None, "metrics": metrics}

        response_text = data.get("response", "")
        if not isinstance(response_text, str):
            raise RuntimeError("resposta incompleta do Ollama")
        return {"content": response_text.strip(), "tool_calls": None, "metrics": metrics}

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(f"User: {content}")
        return "\n".join(parts)

    def get_info(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "origin": "local",
            "backend": "ollama",
            "type": "validação técnica local",
        }


class ModelUnavailableAdapter:
    """Adaptador substituto quando o modelo real não está disponível."""

    def __init__(self, reason: str = "modelo indisponível") -> None:
        self.reason = reason

    def is_available(self) -> bool:
        return False

    def health(self) -> dict[str, Any]:
        return {
            "available": False,
            "model": "nenhum",
            "origin": "nenhum",
            "backend": "nenhum",
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
        tools: list[dict] | None = None,
    ) -> str:
        raise RuntimeError(self.reason)

    def generate_detailed(
        self,
        messages: list[dict[str, Any]],
        stream: bool = False,
        tools: list[dict] | None = None,
    ) -> dict[str, Any]:
        raise RuntimeError(self.reason)

    def get_info(self) -> dict[str, Any]:
        return {
            "model": "nenhum",
            "origin": "nenhum",
            "backend": "nenhum",
            "type": "indisponível",
        }

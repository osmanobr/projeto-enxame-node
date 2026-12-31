import os


class ModelConfig:
    def __init__(self) -> None:
        self.ollama_host = os.environ.get("ENXAME_OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.environ.get("ENXAME_OLLAMA_MODEL", "qwen2.5-coder:1.5b")
        self.ollama_timeout = float(os.environ.get("ENXAME_OLLAMA_TIMEOUT", "60"))

    def is_ollama_configured(self) -> bool:
        return bool(self.ollama_host and self.ollama_model)


model_config = ModelConfig()

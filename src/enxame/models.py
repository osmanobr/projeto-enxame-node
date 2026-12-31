from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

NODE_ROLES = ("training", "inference", "agent", "storage")
TASK_TYPES = NODE_ROLES


class NodeStatus(str, Enum):
    REGISTERING = "registering"
    READY = "ready"
    ASSIGNED = "assigned"
    BUSY = "busy"
    DISCONNECTED = "disconnected"


class HardwareProfile(BaseModel):
    cpu_cores: int = Field(ge=1)
    ram_gb: float = Field(gt=0)
    gpu_type: str | None = None
    gpu_count: int = Field(default=0, ge=0)
    vram_gb: float = Field(default=0, ge=0)
    storage_gb: float = Field(gt=0)


class NetworkProfile(BaseModel):
    download_mbps: float = Field(default=0, ge=0)
    upload_mbps: float = Field(default=0, ge=0)


class NodeRegistration(BaseModel):
    node_id: str
    software_version: str = "0.1.0"
    hardware: HardwareProfile
    network: NetworkProfile = Field(default_factory=NetworkProfile)
    roles: list[str] = Field(default_factory=lambda: list(NODE_ROLES))
    limits: dict[str, Any] = Field(default_factory=dict)
    peer_url: str | None = None

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, value: list[str]) -> list[str]:
        invalid = [role for role in value if role not in NODE_ROLES]
        if invalid:
            raise ValueError(f"papéis inválidos: {', '.join(invalid)}")
        if not value:
            raise ValueError("informe pelo menos um papel")
        return list(dict.fromkeys(value))

    @field_validator("peer_url")
    @classmethod
    def validate_peer_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip().rstrip("/")
        if not text:
            return None
        if not text.lower().startswith(("http://", "https://")):
            raise ValueError("peer_url deve começar com http:// ou https://")
        if len(text) > 2048:
            raise ValueError("peer_url grande demais")
        return text


class Node(BaseModel):
    node_id: str
    software_version: str
    hardware: HardwareProfile
    network: NetworkProfile
    roles: list[str] = Field(default_factory=lambda: list(NODE_ROLES))
    limits: dict[str, Any] = Field(default_factory=dict)
    status: NodeStatus = NodeStatus.REGISTERING
    active_jobs: list[str] = Field(default_factory=list)
    last_heartbeat: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Heartbeat(BaseModel):
    node_id: str
    status: NodeStatus = NodeStatus.READY
    active_jobs: list[str] = Field(default_factory=list)
    available_ram_gb: float = Field(default=0, ge=0)
    available_vram_gb: float = Field(default=0, ge=0)
    load_percent: float = Field(default=0, ge=0, le=100)


class JobCreate(BaseModel):
    model_artifact: str
    dataset_artifact: str
    strategy: str = "fsdp"
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=1, ge=1)
    requirements: dict[str, Any] = Field(default_factory=dict)


class Job(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid4()))
    model_artifact: str
    dataset_artifact: str
    strategy: str
    epochs: int
    batch_size: int
    requirements: dict[str, Any]
    status: str = "draft"
    rank_assignments: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Checkpoint(BaseModel):
    checkpoint_id: str = Field(default_factory=lambda: str(uuid4()))
    job_id: str
    epoch: int = Field(ge=0)
    step: int = Field(ge=0)
    rank: int = Field(ge=0)
    checkpoint_hash: str
    size_bytes: int = Field(gt=0)


class BlockchainAnchor(BaseModel):
    anchor_id: str = Field(default_factory=lambda: str(uuid4()))
    anchor_type: str
    object_id: str
    object_hash: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1)
    model_artifact: str = Field(default="openai-community/gpt2")
    dataset_artifact: str
    strategy: str = "gloo"
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=1, ge=1)


class Project(BaseModel):
    project_id: str = Field(default_factory=lambda: str(uuid4()))
    owner_id: int
    name: str
    model_artifact: str
    dataset_artifact: str
    strategy: str
    epochs: int
    batch_size: int
    status: str = "draft"
    job_id: str | None = None


class ProjectRunTask(BaseModel):
    synthetic: bool = True
    seq_length: int = Field(default=32, ge=8, le=1024)
    validation_fraction: float = Field(default=0.1, gt=0, lt=1)
    seed: int = Field(default=42, ge=0)
    lease_seconds: int = Field(default=30, ge=5, le=3600)
    max_attempts: int = Field(default=2, ge=1, le=10)


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1)


class ToolRequest(BaseModel):
    tool_name: str
    tool_input: dict[str, Any] = Field(default_factory=dict)


class ModelRegisterRequest(BaseModel):
    model_name: str | None = None
    host: str | None = None


class ModelBenchmarkRequest(BaseModel):
    model_id: str | None = None


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=500)
    kind: str = Field(default="fact", min_length=1, max_length=40)
    conversation_id: str | None = None


class InferenceRequest(BaseModel):
    prompt: str | None = None
    message: str | None = None
    messages: list[dict[str, Any]] | None = None
    system: str | None = None
    tools: list[dict[str, Any]] | None = None
    model: str | None = None
    node_id: str | None = None
    wait_seconds: float = Field(default=60.0, ge=0, le=600)
    lease_seconds: int = Field(default=120, ge=5, le=3600)


class AgentRunRequest(BaseModel):
    message: str | None = None
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    system: str | None = None
    conversation_id: str | None = None
    workspace_name: str | None = None
    workspace_path: str | None = Field(default=None, max_length=1024)
    model: str | None = None
    max_cycles: int = Field(default=6, ge=1, le=12)
    max_tool_calls: int = Field(default=3, ge=1, le=6)
    node_id: str | None = None
    wait_seconds: float = Field(default=120.0, ge=0, le=600)
    lease_seconds: int = Field(default=180, ge=45, le=3600)


class TaskCreate(BaseModel):
    task_type: str
    job_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    requirements: dict[str, Any] = Field(default_factory=dict)
    lease_seconds: int = Field(default=30, ge=1, le=3600)
    max_attempts: int = Field(default=3, ge=1, le=10)

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, value: str) -> str:
        if value not in TASK_TYPES:
            raise ValueError(f"tipo de tarefa inválido: {value}")
        return value


class TaskLeaseRequest(BaseModel):
    lease_id: str = Field(min_length=1)


class TaskStatusUpdate(TaskLeaseRequest):
    status: str = "running"
    message: str | None = None


class TaskCompleteRequest(TaskLeaseRequest):
    result: dict[str, Any] | None = None


class TaskFailRequest(TaskLeaseRequest):
    error: str = ""


class P2PBlock(BaseModel):
    index: int = Field(ge=0)
    hash: str
    size_bytes: int = Field(gt=0)


class P2PArtifactAnnounce(BaseModel):
    node_id: str
    hash: str
    size_bytes: int = Field(ge=0)
    block_size: int = Field(gt=0)
    blocks: list[P2PBlock] = Field(default_factory=list)
    filename: str | None = None
    kind: str | None = None
    license: str | None = None
    source: str | None = None


class P2PTransferReport(BaseModel):
    artifact_hash: str
    from_node_id: str | None = None
    from_peer_url: str | None = None
    to_node_id: str
    success: bool = True
    blocks: int = Field(default=0, ge=0)
    bytes: int = Field(default=0, ge=0)
    error: str | None = None

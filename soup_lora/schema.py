from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Tier = Literal["fast", "batch"]
JobState = Literal["queued", "running", "done", "failed"]
ATTENTION_TARGETS = frozenset(("q_proj", "k_proj", "v_proj", "o_proj"))
ALL_TARGETS = ATTENTION_TARGETS | {"gate_proj", "up_proj", "down_proj"}
TARGET_GROUPS = (frozenset(("q_proj", "v_proj")), ATTENTION_TARGETS, ALL_TARGETS)


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Example(RequestModel):
    instruction: str
    input: str = ""
    output: str


class LoraSpec(RequestModel):
    r: int = Field(ge=4, le=64)
    alpha: int
    targets: list[str]

    @model_validator(mode="after")
    def validate_lora(self) -> "LoraSpec":
        targets = frozenset(self.targets)
        if len(targets) != len(self.targets) or targets not in TARGET_GROUPS:
            raise ValueError("unsupported target modules")
        if self.alpha != 2 * self.r:
            raise ValueError("alpha must equal twice the rank")
        return self


class TrainSpec(RequestModel):
    lr: float = Field(ge=1e-4, le=2e-4, allow_inf_nan=False)
    epochs: int = Field(ge=1, le=2)
    batch_size: int = Field(ge=1, le=16)
    max_len: int = Field(ge=128, le=1024)
    seed: int


class TrainingRequest(RequestModel):
    lora: LoraSpec
    train: TrainSpec


class JobRequest(TrainingRequest):
    job_id: str = Field(min_length=1)
    tier: Tier
    # Small fixtures use the same contract and optimizer as scenario-sized jobs.
    examples: Annotated[list[Example], Field(min_length=1, max_length=320)]


class AcceptedJob(BaseModel):
    job_id: str
    token: str
    tier: Tier
    deadline: float


class JobStatus(BaseModel):
    status: JobState
    done_steps: int
    total_steps: int
    loss: float | None
    done_at: float | None

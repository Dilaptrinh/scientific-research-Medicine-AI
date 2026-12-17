from typing import Literal

from pydantic import BaseModel, Field


class RagKnowledgeResponse(BaseModel):
    active_ingredient: str | None = None
    strength: str | None = None
    indication: str | None = None
    warning: str | None = None
    source_document_id: str | None = None
    source_url: str | None = None
    source_note: str | None = None


class RagCandidateResponse(BaseModel):
    medicine_id: str
    medicine_name: str
    similarity: float = Field(ge=-1, le=1)
    average_similarity: float = Field(ge=-1, le=1)
    matched_image_count: int = Field(ge=1)
    source_document_ids: list[str]
    knowledge: RagKnowledgeResponse | None = None


class PillRagResponse(BaseModel):
    status: str
    threshold: float = Field(ge=0, le=1)
    answer: str
    candidates: list[RagCandidateResponse]


class TextRagRequest(BaseModel):
    question: str = Field(min_length=1)


class TextRagResponse(BaseModel):
    answer: str
    medicine_name: str | None = None
    source: str | None = None


class WorkflowArtifactResponse(BaseModel):
    label: str
    url: str
    kind: Literal["image", "json"]


class WorkflowStepResponse(BaseModel):
    key: str
    label: str
    status: Literal["completed", "warning", "error"]
    summary: str
    artifacts: list[WorkflowArtifactResponse] = Field(default_factory=list)


class WorkflowRunResponse(BaseModel):
    conversation_id: str
    run_id: str
    folder_path: str
    created_at: str
    expires_at: str
    steps: list[WorkflowStepResponse] = Field(default_factory=list)


class FullRagResponse(TextRagResponse):
    image_status: str
    image_similarity: float | None = None
    predictions: list[dict[str, object]] = Field(default_factory=list)
    graph_warnings: list[str] = Field(default_factory=list)
    candidate_combinations: list[dict[str, object]] = Field(default_factory=list)
    workflow_run: WorkflowRunResponse | None = None


class CropGroupAssignment(BaseModel):
    crop_id: int = Field(ge=1)
    group_id: int | None = Field(ge=1)


class ConfirmCropsRequest(BaseModel):
    conversation_id: str
    run_id: str
    assignments: list[CropGroupAssignment]


class CancelConfirmationRequest(BaseModel):
    conversation_id: str
    run_id: str


class MedicineMatchChoice(BaseModel):
    group_id: int = Field(ge=1)
    selection: str | None


class ConfirmMedicineMatchesRequest(BaseModel):
    conversation_id: str
    run_id: str
    choices: list[MedicineMatchChoice]


class GeminiVisionResponse(BaseModel):
    answer: str
    model: str

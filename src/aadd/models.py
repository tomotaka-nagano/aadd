from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue, StringConstraints, model_validator


def identifier() -> str:
    return uuid4().hex


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class Clarification(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=1, max_length=500)
    blocking: bool
    options: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]] = Field(
        default_factory=list, max_length=6)


class ClarificationAnswer(BaseModel):
    kind: Literal['option', 'text', 'unknown']
    value: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ''
    confirmed: bool = False

    @model_validator(mode='after')
    def valid_answer(self):
        if self.kind != 'unknown' and not self.value:
            raise ValueError('選択肢を選ぶか、回答を入力してください。')
        if self.kind == 'unknown' and self.confirmed:
            raise ValueError('「分からない」は変更後の仕様に反映できません。')
        return self


class DraftChange(BaseModel):
    id: str = Field(default_factory=identifier, min_length=1, max_length=100)
    summary: str = Field(min_length=1, max_length=2000)
    before: str | None = Field(default=None, max_length=12000)
    after: str | None = Field(default=None, max_length=12000)
    sources: list[str] = Field(default_factory=list, max_length=100)
    unknowns: list[str] = Field(default_factory=list, max_length=100)
    questions: list[Clarification] = Field(default_factory=list, max_length=12)


class Change(DraftChange):
    answers: dict[int, ClarificationAnswer] = Field(default_factory=dict, max_length=12)

    @model_validator(mode='after')
    def valid_answers(self):
        for index, answer in self.answers.items():
            if not 0 <= index < len(self.questions):
                raise ValueError('回答に対応する質問がありません。')
            if answer.kind == 'option' and answer.value not in self.questions[index].options:
                raise ValueError('質問にない選択肢が回答に指定されています。')
        return self

    def hold_reasons(self) -> list[str]:
        reasons = [] if self.after and self.after.strip() else ['変更後の挙動・仕様が未記載']
        for index, question in enumerate(self.questions):
            answer = self.answers.get(index)
            if question.blocking and (not answer or not answer.confirmed):
                status = '未回答' if not answer else '分からない' if answer.kind == 'unknown' else '未反映'
                reasons.append(f'{status}：{question.prompt}')
        return reasons

    def confirmed_details(self) -> list[str]:
        return [f'{question.prompt} → {self.answers[index].value}' for index, question in enumerate(self.questions)
                if index in self.answers and self.answers[index].confirmed]

    def proposal_data(self) -> dict:
        return {**self.model_dump(exclude={'questions', 'answers'}), 'confirmed_details': self.confirmed_details()}


class Extraction(BaseModel):
    changes: list[DraftChange] = Field(max_length=100)


class SpecificationSearch(BaseModel):
    query: str = Field(min_length=1, max_length=160)
    question: str = Field(min_length=1, max_length=500)


class ExtractionPlan(Extraction):
    searches: list[SpecificationSearch] = Field(default_factory=list, max_length=12)
    search_reason: str = Field(default='', max_length=500)


class RefinedChange(DraftChange):
    evidence_ids: list[str] = Field(default_factory=list, max_length=6)


class Refinement(ExtractionPlan):
    changes: list[RefinedChange] = Field(max_length=100)
    reviewed_evidence_ids: list[str] = Field(default_factory=list, max_length=6)


class MaskPreview(BaseModel):
    message: str
    system_prompt: str
    response_schema: dict[str, JsonValue]


class ChangeUpdate(BaseModel):
    changes: list[Change] = Field(min_length=1, max_length=100)
    revision: int = Field(ge=0)

    @model_validator(mode='after')
    def unique_ids(self):
        if len({item.id for item in self.changes}) != len(self.changes):
            raise ValueError('変更IDが重複しています。')
        return self


class RunRequest(BaseModel):
    revision: int = Field(ge=0)


class ProposedClarificationAnswer(BaseModel):
    index: int = Field(ge=0, lt=12, strict=True)
    value: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class RequirementWording(BaseModel):
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    before: str | None = Field(max_length=12000)
    after: str | None = Field(max_length=12000)
    clarification_answers: list[ProposedClarificationAnswer] = Field(default_factory=list, max_length=12)

    def validate_answers_for(self, draft: Change) -> None:
        indexes = {answer.index for answer in self.clarification_answers}
        if (len(indexes) != len(self.clarification_answers)
                or any(index >= len(draft.questions) for index in indexes)):
            raise ValueError('推敲案の回答に対応する確認質問を特定できません。')


ChatMessage = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class RequirementChatReply(BaseModel):
    reply: ChatMessage
    proposal: RequirementWording | None = None


class RequirementChatTurn(BaseModel):
    message: ChatMessage
    response: RequirementChatReply


class RequirementChatRequest(RunRequest):
    draft: Change
    message: ChatMessage
    history: list[RequirementChatTurn] = Field(default_factory=list, max_length=8)


class Attachment(BaseModel):
    id: str = Field(default_factory=identifier)
    filename: str
    text: str
    warnings: list[str] = Field(default_factory=list)


class Candidate(BaseModel):
    document_id: str
    file_path: str
    title: str
    max_score: float = Field(allow_inf_nan=False)


class Snapshot(BaseModel):
    document_id: str
    file_path: str
    text: str
    sha256: str
    redactor_content_hash: str | None = None


class Assessment(BaseModel):
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    model: str


class Generated(BaseModel):
    modified: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    change_ids: list[str] = Field(min_length=1)


class DocumentEdit(BaseModel):
    start_line: int = Field(ge=1, strict=True)
    end_line: int = Field(ge=1, strict=True)
    old_text: str = Field(min_length=1)
    new_text: str


class GeneratedEdits(BaseModel):
    edits: list[DocumentEdit] = Field(min_length=1)
    summary: str = Field(min_length=1)
    change_ids: list[str] = Field(min_length=1)


class PartialGeneratedEdits(BaseModel):
    edits: list[DocumentEdit]
    summary: str
    change_ids: list[str]


class Proposal(Generated):
    id: str = Field(default_factory=identifier)
    document_id: str
    file_path: str
    original: str
    diff: str


RunStatus = Literal['running', 'completed', 'review', 'failed', 'interrupted']


class Run(BaseModel):
    id: str = Field(default_factory=identifier)
    kind: Literal['extract', 'generate']
    revision: int
    status: RunStatus = 'running'
    stage: str = 'queued'
    created_at: str = Field(default_factory=timestamp)
    changes: list[Change] = Field(default_factory=list)
    evidence_candidates: dict[str, list[Candidate]] = Field(default_factory=dict)
    candidates: dict[str, list[Candidate]] = Field(default_factory=dict)
    documents: dict[str, Snapshot] = Field(default_factory=dict)
    assessments: dict[str, dict[str, Assessment]] = Field(default_factory=dict)
    selections: dict[str, str] = Field(default_factory=dict)
    proposals: dict[str, Proposal] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    progress: list[str] = Field(default_factory=list)
    active_steps: dict[str, str] = Field(default_factory=dict)
    extraction_draft: list[DraftChange] | None = None
    held_requirements: list[str] = Field(default_factory=list)
    attempt: int = Field(default=1, ge=1)


class SpecSelection(BaseModel):
    version: str
    paths: list[str] = Field(min_length=1)


class Project(BaseModel):
    id: str = Field(default_factory=identifier)
    title: str
    request: str
    created_at: str = Field(default_factory=timestamp)
    revision: int = 0
    attachments: list[Attachment] = Field(default_factory=list)
    spec_selection: SpecSelection | None = None
    changes: list[Change] = Field(default_factory=list)
    runs: list[Run] = Field(default_factory=list)

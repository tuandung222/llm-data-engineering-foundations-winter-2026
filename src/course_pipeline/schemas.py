"""Module 5: Pydantic v2 schema validation, SHA-256 checksums, and dataset manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


class ChatMessage(BaseModel):
    """A single chat turn in an SFT instruction-tuning example."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("content must not be empty or whitespace only")
        return cleaned


class SFTExample(BaseModel):
    """Validated supervised fine-tuning record."""

    id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    language: Literal["vi", "en"]
    messages: list[ChatMessage] = Field(..., min_length=2)
    token_estimate: int = Field(..., gt=0)

    @model_validator(mode="after")
    def _check_roles(self) -> SFTExample:
        roles = {msg.role for msg in self.messages}
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("messages must contain at least one 'user' and one 'assistant' turn")
        return self


class DatasetManifest(BaseModel):
    """Immutable metadata record documenting dataset lineage and integrity."""

    dataset_name: str
    version: str
    run_date: str
    created_at: str
    row_count: int = Field(..., ge=0)
    content_sha256: str = Field(..., min_length=64, max_length=64)
    parent_sources: list[str]
    stats: dict[str, Any] = Field(default_factory=dict)


def validate_sft_records(
    records: list[dict[str, Any]],
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    """Split candidate SFT records into valid ``SFTExample`` items and rejected dicts."""
    valid: list[SFTExample] = []
    rejected: list[dict[str, Any]] = []

    for record in records:
        try:
            valid.append(SFTExample.model_validate(record))
        except ValidationError as exc:
            rejected.append(
                {
                    "id": record.get("id", "<missing>"),
                    "errors": [err["msg"] for err in exc.errors()],
                }
            )

    return valid, rejected


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(manifest: DatasetManifest, path: Path) -> Path:
    """Serialize a ``DatasetManifest`` to JSON atomically."""
    from course_pipeline.orchestrator import atomic_write_text

    atomic_write_text(
        json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n",
        path,
    )
    return path

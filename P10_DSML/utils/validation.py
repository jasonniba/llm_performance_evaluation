"""Contrôles de qualité du pipeline documentaire SportSee (Pydantic v2)."""
from typing import Annotated

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator


def non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Le texte ne doit pas être vide.")
    return value


NonBlank = Annotated[str, AfterValidator(non_blank)]


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")

    source: NonBlank
    filename: NonBlank
    category: NonBlank
    full_path: NonBlank
    sheet: NonBlank | None = None


class SourceDocument(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    page_content: NonBlank
    metadata: DocumentMetadata

    @field_validator("page_content", mode="before")
    @classmethod
    def clean_text(cls, value):
        if isinstance(value, str):
            # Conserver les espaces et colonnes des tableaux Excel.
            return value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        return value


class ChunkMetadata(DocumentMetadata):
    chunk_id_in_doc: int = Field(ge=0)
    start_index: int = Field(ge=0)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    id: NonBlank
    text: NonBlank
    metadata: ChunkMetadata


def validate_documents(documents: list[dict]) -> list[dict]:
    if not documents:
        raise ValueError("Aucun document à indexer.")
    return [SourceDocument.model_validate(doc).model_dump(exclude_none=True)
            for doc in documents]


def validate_chunks(chunks: list[dict], max_size: int) -> list[dict]:
    if not chunks or max_size < 1:
        raise ValueError("Chunks absents ou taille maximale invalide.")
    validated = []
    seen = set()
    for raw in chunks:
        chunk = DocumentChunk.model_validate(raw)
        if chunk.id in seen:
            raise ValueError(f"Identifiant de chunk dupliqué : {chunk.id}")
        if len(chunk.text) > max_size:
            raise ValueError(f"Chunk {chunk.id} trop long : {len(chunk.text)} caractères.")
        seen.add(chunk.id)
        validated.append(chunk.model_dump(exclude_none=True))
    return validated


def validate_embeddings(embeddings, expected_count: int,
                        expected_dim: int | None = None) -> np.ndarray:
    if expected_count < 1 or (expected_dim is not None and expected_dim < 1):
        raise ValueError("Nombre de vecteurs ou dimension attendue invalide.")
    array = np.asarray(embeddings)
    if array.ndim != 2 or array.shape[0] != expected_count or array.shape[1] == 0:
        raise ValueError(f"Matrice d'embeddings incohérente : {array.shape}.")
    if expected_dim is not None and array.shape[1] != expected_dim:
        raise ValueError(f"Dimension {array.shape[1]} au lieu de {expected_dim}.")
    if array.dtype.kind not in "fiu":
        raise ValueError("Les embeddings doivent être numériques.")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Les embeddings contiennent NaN ou Inf.")
    norms = np.linalg.norm(array.astype(np.float64), axis=1)
    if np.any(norms == 0):
        raise ValueError("Au moins un embedding est nul.")
    return np.ascontiguousarray(array)

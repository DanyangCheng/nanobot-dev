from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .embedding import DistanceMetric


@dataclass(frozen=True)
class CollectionConfig:
    dimension: int
    embedding_model: str
    distance_metric: DistanceMetric = DistanceMetric.COSINE


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    dimension: int
    embedding_model: str
    distance_metric: DistanceMetric
    count: int | None = None



@dataclass(frozen=True)
class VectorMemory:
    id: str
    text: str

    embedding: list[float] | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    created_at: datetime = field(default_factory=datetime.now)

    updated_at: datetime = field(default_factory=datetime.now)

@dataclass(frozen=True)
class KVMemory:
    key: str
    value: str
    metadata: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

@dataclass(frozen=True)
class SearchResult:
    id: str
    text : str
    score: float
    metadata: dict
    memory : VectorMemory | None = None

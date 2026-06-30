from typing import Any
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class SearchResult:
    id: str
    text: str
    score: float
    metadata: dict


@dataclass
class VectorMemory:
    id: str
    text: str

    embedding: list[float] | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    created_at: datetime = field(default_factory=datetime.now)

    updated_at: datetime = field(default_factory=datetime.now)
    
@dataclass
class KVMemory:
    key: str
    value: str
    metadata: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
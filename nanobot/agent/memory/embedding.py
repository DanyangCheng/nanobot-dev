from enum import Enum
from typing import Protocol


class DistanceMetric(str, Enum):
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dot_product"



class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def model_id(self) -> str: ...
    async def embed_text(self, text: str) -> list[float]: ...
    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...












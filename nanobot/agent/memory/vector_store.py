from dataclasses import dataclass, replace
from typing import Any

from .embedding import DistanceMetric, EmbeddingProvider
from .protocols import (
    CollectionConfig,
    EmbeddingCompatibilityError,
    SearchResult,
    StoreNotInitializedError,
    VectorBackend,
    VectorMemory,
)


@dataclass
class SearchOptions:
    top_k : int = 5
    filters: dict[str, Any] | None = None
    score_threshold : float | None = None
    hybrid : bool = False
    rerank : bool = False
    include_metadata : bool = False
    include_vector : bool = False




class VectorMemoryStore:
    """
        Memory store for vectorized memories, e.g. from a vector store.
    """
    def __init__(
        self,
        backend: VectorBackend,
        embedding_provider: EmbeddingProvider,
        collection: str = "memory",
        distance_metric: DistanceMetric = DistanceMetric.COSINE,
    ):
        self._backend = backend
        self._embedding = embedding_provider
        self._collection = collection
        self._distance_metric = distance_metric
        self._ready = False

    @classmethod
    async def create(
        cls,
        backend: VectorBackend,
        embedding_provider: EmbeddingProvider,
        collection: str = "memory",
        distance_metric: DistanceMetric = DistanceMetric.COSINE,
        recreate: bool = False,
    ) -> "VectorMemoryStore":

        store = cls(backend, embedding_provider, collection, distance_metric)
        await store.initialize(recreate=recreate)
        return store

    async def initialize(self, *, recreate: bool = False) -> None:
        if recreate:
            await self._backend.delete_collection(self._collection)

        info = await self._backend.get_collection_info(self._collection)
        expected_dim = self._embedding.dimension
        expected_model = self._embedding.model_id

        if info is None:
            await self._backend.create_collection(
                self._collection,
                CollectionConfig(
                    dimension=expected_dim,
                    embedding_model=expected_model,
                    distance_metric=self._distance_metric,
                ),
            )
        else:
            mismatches = []
            if info.dimension != expected_dim:
                mismatches.append(f"Dimension {info.dimension} -> {expected_dim}")
            if info.embedding_model != expected_model:
                mismatches.append(f"Model '{info.embedding_model}' -> '{expected_model}'")

            if mismatches:
                raise EmbeddingCompatibilityError

            self._distance_metric = info.distance_metric

        self._ready = True

    def _ensure_ready(self) -> None:
        if not self._ready:
            raise StoreNotInitializedError

    async def drop(self) -> None:
        await self._backend.delete_collection(self._collection)
        self._ready = False

    async def gets(self, ids: list[str]) -> list[VectorMemory]:
        return await self._backend.gets(self._collection, ids)

    async def delete(self, ids: list[str]):
        await self._backend.delete(self._collection, ids)

    async def search(
    self,
    query: str,
    options: SearchOptions | None = None,
    ) -> list[SearchResult]:
        self._ensure_ready()
        options = options or SearchOptions()
        vector = await self._embed(query)

        return await self._search_by_vector(
            vector,
            options,
        )

    async def _search_by_vector(self, vector, options: SearchOptions | None = None) -> list[SearchResult]:
        options = options or SearchOptions()

        if options.hybrid:
            raise NotImplementedError("hybrid search not implemented")
        if options.rerank:
            raise NotImplementedError("rerank not implemented")

        raw_results = await self._backend.search(
            collection=self._collection,
            vector=vector,
            top_k=options.top_k,
            filters=options.filters,
        )

        if options.score_threshold is not None:
            raw_results = [r for r in raw_results if r.score >= options.score_threshold]

        results = []
        for r in raw_results:
            memory = r.memory
            if memory is not None and not options.include_vector:
                memory = replace(memory, embedding=None)

            metadata = r.metadata if options.include_metadata else {}

            results.append(replace(r, memory=memory, metadata=metadata))

        return results


    async def clear(self) -> None:
        await self._backend.clear(self._collection)

    async def upsert(
    self,
    record: VectorMemory,
    ) -> str:
        self._ensure_ready()
        if not record.embedding:
            embedding = await self._embed(record.text)
            record = replace(record, embedding=embedding)

        await self._backend.upsert(self._collection, record)
        return record.id

    async def batch_upsert(self, records: list[VectorMemory]):
        if not records:
            return []

        texts = []
        index = []

        for i, record in enumerate(records):
            if not record.embedding:
                texts.append(record.text)
                index.append(i)

        if texts:
            embeddings = await self._embed_batch(texts)

            records = list(records)

            for i, embedding in zip(index, embeddings):
                records[i] = replace(
                    records[i],
                    embedding=embedding,
                )
        await self._backend.batch_upsert(
            self._collection,
            records,
        )

        return [r.id for r in records]

    async def _embed(self, text: str) -> list[float]:
        return await self._embedding.embed_text(text)

    async def _embed_batch(self,
                    texts: list[str]):
        return await self._embedding.embed_batch(texts)

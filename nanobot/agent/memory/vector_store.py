from .protocols import VectorBackend
from .embedding import EmbeddingProvider
from dataclasses import dataclass, replace
from typing import Any
from .protocols import VectorMemory, SearchResult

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
    ):
        self._backend = backend
        self._embedding = embedding_provider
        self._collection = collection
        

    async def gets(self, ids: list[str]) -> list[VectorMemory]:
        return await self._backend.gets(self._collection, ids)
        
    async def delete(self, ids: list[str]):
        await self._backend.delete(self._collection, ids)
        
    async def search(
    self,
    query: str,
    options: SearchOptions = SearchOptions(),
    ) -> list[SearchResult]:
        vector = await self._embed(query)

        return await self._search_by_vector(
            vector,
            options,
        )
    
    async def _search_by_vector(self,vector, options: SearchOptions) -> list[SearchResult]:
        results = await self._backend.search(
            collection=self._collection,
            vector=vector,
            top_k=options.top_k,
            filters=options.filters,
        )

        if options.score_threshold is not None:
            results = [
                r
                for r in results
                if r.score >= options.score_threshold
            ]
    
    
    def clear(self) -> None:
        pass
    
    async def upsert(
    self,
    record: VectorMemory,
    ) -> str:
        if not record.embedding:
            embedding = await self._embed(record.content)
            record = replace(record, embedding=embedding)

        await self._backend.add(self._collection, record)
        return record.id
    
    async def batch_upsert(self, records: list[VectorMemory]):
        if not records:
            return []

        texts = []
        index = []

        for i, record in enumerate(records):
            if not record.embedding:
                texts.append(record.content)
                index.append(i)

        if texts:
            embeddings = await self._embed_batch(texts)

            records = list(records)

            for i, embedding in zip(index, embeddings):
                records[i] = replace(
                    records[i],
                    embedding=embedding,
                )
        await self._backend.batch_add(
            self._collection,
            records,
        )

        return [r.id for r in records]

    async def _embed(self, text: str) -> list[float]:
        return await self._embedding.embed_text(text)
    
    async def _embed_batch(self,
                    texts: list[str]):
        return await self._embedding.embed_batch(texts)
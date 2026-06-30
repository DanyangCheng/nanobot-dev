import json
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

from nanobot.agent.memory.embedding import DistanceMetric
from nanobot.agent.memory.models import CollectionConfig, CollectionInfo, SearchResult, VectorMemory
from nanobot.agent.memory.protocols import CollectionNotFoundError, UnsupportedDimensionError

FIXED_EMBEDDING_DIMENSION = 1024

_METRIC_OPERATORS: dict[DistanceMetric, str] = {
    DistanceMetric.COSINE: "<=>",
    DistanceMetric.EUCLIDEAN: "<->",
    DistanceMetric.DOT_PRODUCT: "<#>",
}


def _score_expression(metric: DistanceMetric, distance_col: str) -> str:

    if metric == DistanceMetric.COSINE:
        # cosine distance -> cosine similarity
        return f"1 - ({distance_col})"
    elif metric == DistanceMetric.EUCLIDEAN:
        # L2 distance
        return f"1.0 / (1.0 + ({distance_col}))"
    elif metric == DistanceMetric.DOT_PRODUCT:
        # dot product
        return f"-1 * ({distance_col})"
    else:
        raise ValueError(f"Unknown distance_metric: {metric}")


class PgVectorBackend:
    """
    PostgreSQL + pgvector VectorBackend。

        Usage:
        backend = await PgVectorBackend.create(dsn="postgresql://...")
        ...
        await backend.close()
    """

    def __init__(self, pool: asyncpg.Pool):
        self._pool = pool
        self._collection_cache: dict[str, CollectionInfo] = {}

    @classmethod
    async def create(cls, dsn: str, **pool_kwargs: Any) -> "PgVectorBackend":
        async def _init_connection(conn: asyncpg.Connection) -> None:
            await register_vector(conn)

        pool = await asyncpg.create_pool(dsn, init=_init_connection, **pool_kwargs)
        return cls(pool)

    async def close(self) -> None:
        await self._pool.close()


    async def _get_collection_info_uncached(
        self, conn: asyncpg.Connection, collection: str
    ) -> CollectionInfo | None:
        row = await conn.fetchrow(
            """
            SELECT name, dimension, embedding_model, distance_metric
            FROM vector_collection
            WHERE name = $1
            """,
            collection,
        )
        if row is None:
            return None
        return CollectionInfo(
            name=row["name"],
            dimension=row["dimension"],
            embedding_model=row["embedding_model"],
            distance_metric=DistanceMetric(row["distance_metric"]),
        )

    async def _require_collection_info(
        self, conn: asyncpg.Connection, collection: str
    ) -> CollectionInfo:
        if collection in self._collection_cache:
            return self._collection_cache[collection]

        info = await self._get_collection_info_uncached(conn, collection)
        if info is None:
            raise CollectionNotFoundError(
                f"Collection '{collection}' do not exist."
            )
        self._collection_cache[collection] = info
        return info

    @staticmethod
    def _row_to_memory(row: asyncpg.Record) -> VectorMemory:
        embedding = row["embedding"]
        return VectorMemory(
            id=row["id"],
            text=row["text"],
            embedding=list(embedding) if embedding is not None else None,
            metadata=row["metadata"] or {},
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def upsert(self, collection: str, record: VectorMemory) -> None:
        async with self._pool.acquire() as conn:
            await self._require_collection_info(conn, collection)
            await conn.execute(
                """
                INSERT INTO vector_memory (id, collection, text, embedding, metadata, updated_at)
                VALUES ($1, $2, $3, $4, $5::jsonb, now())
                ON CONFLICT (id) DO UPDATE SET
                    collection = EXCLUDED.collection,
                    text       = EXCLUDED.text,
                    embedding  = EXCLUDED.embedding,
                    metadata   = EXCLUDED.metadata
                """,
                record.id,
                collection,
                record.text,
                record.embedding,
                json.dumps(record.metadata),
            )

    async def batch_upsert(self, collection: str, records: list[VectorMemory]) -> None:
        if not records:
            return

        async with self._pool.acquire() as conn:
            await self._require_collection_info(conn, collection)
            async with conn.transaction():
                await conn.executemany(
                    """
                    INSERT INTO vector_memory (id, collection, text, embedding, metadata, updated_at)
                    VALUES ($1, $2, $3, $4, $5::jsonb, now())
                    ON CONFLICT (id) DO UPDATE SET
                        collection = EXCLUDED.collection,
                        text       = EXCLUDED.text,
                        embedding  = EXCLUDED.embedding,
                        metadata   = EXCLUDED.metadata
                    """,
                    [
                        (r.id, collection, r.text, r.embedding, json.dumps(r.metadata))
                        for r in records
                    ],
                )

    async def search(
        self,
        collection: str,
        vector: list[float],
        top_k: int,
        filters: dict | None,
    ) -> list[SearchResult]:
        async with self._pool.acquire() as conn:
            info = await self._require_collection_info(conn, collection)
            operator = _METRIC_OPERATORS[info.distance_metric]
            score_expr = _score_expression(info.distance_metric, f"embedding {operator} $2")

            filters_json = json.dumps(filters) if filters else None

            rows = await conn.fetch(
                f"""
                SELECT id, text, embedding, metadata, created_at, updated_at,
                       {score_expr} AS score
                FROM vector_memory
                WHERE collection = $1
                  AND ($3::jsonb IS NULL OR metadata @> $3::jsonb)
                ORDER BY embedding {operator} $2
                LIMIT $4
                """,
                collection,
                vector,
                filters_json,
                top_k,
            )

            return [
                SearchResult(
                    id = row["id"],
                    text = row["text"],
                    memory=self._row_to_memory(row),
                    score=row["score"],
                    metadata=row["metadata"] or {},
                )
                for row in rows
            ]

    async def delete(self, collection: str, ids: list[str]) -> None:
        if not ids:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                DELETE FROM vector_memory
                WHERE collection = $1 AND id = ANY($2::text[])
                """,
                collection,
                ids,
            )

    async def clear(self, collection: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM vector_memory WHERE collection = $1",
                collection,
            )

    async def gets(self, collection: str, ids: list[str]) -> list[VectorMemory]:
        if not ids:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, text, embedding, metadata, created_at, updated_at
                FROM vector_memory
                WHERE collection = $1 AND id = ANY($2::text[])
                """,
                collection,
                ids,
            )
            return [self._row_to_memory(row) for row in rows]

    # -- collection 生命周期 ---------------------------------------------------

    async def create_collection(self, collection: str, config: CollectionConfig) -> None:
        if config.dimension != FIXED_EMBEDDING_DIMENSION:
            raise UnsupportedDimensionError

        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO vector_collection (name, dimension, embedding_model, distance_metric)
                VALUES ($1, $2, $3, $4)
                ON CONFLICT (name) DO NOTHING
                """,
                collection,
                config.dimension,
                config.embedding_model,
                config.distance_metric.value,
            )
        self._collection_cache.pop(collection, None)

    async def delete_collection(self, collection: str) -> None:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "DELETE FROM vector_memory WHERE collection = $1", collection
                )
                await conn.execute(
                    "DELETE FROM vector_collection WHERE name = $1", collection
                )
        self._collection_cache.pop(collection, None)

    async def get_collection_info(self, collection: str) -> CollectionInfo | None:
        async with self._pool.acquire() as conn:
            info = await self._get_collection_info_uncached(conn, collection)
        if info is not None:
            self._collection_cache[collection] = info
        else:
            self._collection_cache.pop(collection, None)
        return info

    async def list_collections(self) -> list[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT name FROM vector_collection ORDER BY name")
            return [row["name"] for row in rows]

    async def ensure_schema(self) -> None:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_extension(conn)
                await self._ensure_collection_table(conn)
                await self._ensure_memory_table(conn)
                await self._ensure_memory_indexes(conn)
                await self._ensure_updated_at_trigger(conn)

    async def _ensure_extension(self, conn: asyncpg.Connection) -> None:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

    async def _ensure_collection_table(self, conn: asyncpg.Connection) -> None:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vector_collection (
                name             text PRIMARY KEY,
                dimension        integer NOT NULL,
                embedding_model  text NOT NULL,
                distance_metric  text NOT NULL DEFAULT 'cosine'
                                 CHECK (distance_metric IN ('cosine', 'euclidean', 'dot_product')),
                created_at       timestamptz NOT NULL DEFAULT now()
            )
            """
        )

    async def _ensure_memory_table(self, conn: asyncpg.Connection) -> None:
        await conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS vector_memory (
                id         text PRIMARY KEY,
                collection text NOT NULL DEFAULT 'memory',
                text       text NOT NULL,
                embedding  vector({FIXED_EMBEDDING_DIMENSION}) NOT NULL,
                metadata   jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                created_at timestamptz NOT NULL DEFAULT now(),
                updated_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )

    async def _ensure_memory_indexes(self, conn: asyncpg.Connection) -> None:
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vm_collection ON vector_memory (collection)"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vm_metadata ON vector_memory USING gin (metadata)"
        )
        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_vm_session
            ON vector_memory ((metadata ->> 'session_key'))
            """
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vm_updated ON vector_memory (updated_at DESC)"
        )

        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_vm_embedding_hnsw
            ON vector_memory USING hnsw (embedding vector_cosine_ops)
            """
        )

    async def _ensure_updated_at_trigger(self, conn: asyncpg.Connection) -> None:
        await conn.execute(
            """
            CREATE OR REPLACE FUNCTION vector_memory_set_updated_at()
            RETURNS trigger AS $$
            BEGIN
                NEW.updated_at = now();
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql
            """
        )

        trigger_exists = await conn.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_trigger
                WHERE tgname = 'trg_vm_updated_at'
                  AND tgrelid = 'vector_memory'::regclass
            )
            """
        )
        if not trigger_exists:
            await conn.execute(
                """
                CREATE TRIGGER trg_vm_updated_at
                BEFORE UPDATE ON vector_memory
                FOR EACH ROW
                EXECUTE FUNCTION vector_memory_set_updated_at()
                """
            )

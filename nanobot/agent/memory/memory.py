from .file_store import FileMemoryStore
from .kv_store import KVMemoryStore
from .vector_store import VectorMemoryStore


class MemoryManager:

    def __init__(
        self,
        file_store: FileMemoryStore,
        vector_store: VectorMemoryStore,
        kv_store: KVMemoryStore,
    ):
        self.file = file_store
        self.vector = vector_store
        self.kv = kv_store

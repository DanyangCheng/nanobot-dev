from nanobot.agent.memory.protocols import KVBackend
from nanobot.agent.memory.models import (KVMemory)

class KVMemoryStore:

    def __init__(
        self,
        backend: KVBackend,
        collection: str = "memory",
    ):
        pass
    async def put(self,key, value, metadata):
        pass

    async def get(self, key) -> KVMemory:
        pass
    
    async def delete(self, key):
        pass
    
    async def scan(self, conditions) -> list[KVMemory]:
        pass
    
    async def exists(self,prefix) -> list[KVMemory]:
        pass
    
    async def clear(self):
        pass
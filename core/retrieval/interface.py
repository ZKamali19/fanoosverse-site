from abc import ABC, abstractmethod
from .contract import SearchRequest, SearchResponse

class Retriever(ABC):
    @abstractmethod
    def search(self, request: SearchRequest) -> SearchResponse:
        """Run a search and return ranked hits."""
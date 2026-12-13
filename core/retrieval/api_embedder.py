"""Query embedder that calls the team's embedding API (core/embedding, Qwen3).
Needs EMBEDDING_API_KEY (env var or .env). Documents were embedded without an
instruction; Qwen3 works best when the *query* gets one, as done here."""
TASK = "Given a job search query, retrieve relevant job ads"
 
def _load_client():
    try:  # run from core/
        from embedding.client import EmbeddingClient
        from embedding.settings import load_settings
    except ImportError:  # run from the repo root
        from core.embedding.client import EmbeddingClient
        from core.embedding.settings import load_settings
    return EmbeddingClient(load_settings())
 
class ApiEmbedder:
    def __init__(self, client=None, task: str = TASK):
        self._client = client
        self.task = task
    def embed_query(self, text: str) -> list[float]:
        if self._client is None:
            self._client = _load_client()
        result = self._client.embed([f"Instruct: {self.task}\nQuery: {text}"])
        return result.vectors[0]
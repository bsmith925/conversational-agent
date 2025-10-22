# Retriever Design

This document provides a detailed design for the `Retriever` abstraction. The `Retriever` is the high-level component responsible for orchestrating the retrieval process. It uses the other framework components (`Embedder`, `Database`, etc.) to execute a specific strategy for finding relevant documents based on a user's query.

## 1. Core Responsibility

The `Retriever` is the "brains" of the search operation. While the `Database` component performs the literal vector search, the `Retriever` defines the *strategy* for how that search is conducted. Its responsibilities include:
-   **Query Transformation**: Modifying or enriching the user's query *before* it is embedded, if necessary.
-   **Orchestration**: Coordinating the use of other components (`Embedder`, `Database`, and potentially LLMs) to execute the retrieval plan.
-   **Result Combination**: Combining results from multiple sources if the strategy calls for it (e.g., in hybrid search).

## 2. Abstraction

The `Retriever` interface is simple: it takes a string query and returns a list of search results. All the complexity of the retrieval strategy is hidden within the concrete implementation.

```python
from abc import ABC, abstractmethod
from typing import List
from ..models import SearchResult # Assuming a Pydantic model

class Retriever(ABC):
    """
    Base class for all retrieval strategies.
    """
    @abstractmethod
    async def retrieve(self, query: str) -> List[SearchResult]:
        """
        Takes a user query string and returns a list of relevant SearchResult objects.
        """
        pass
```

## 3. Proposed Implementations

This is where the modularity of the framework truly shines. Different retrievers can be created to implement a wide range of search techniques.

### `VectorRetriever`
-   **Strategy**: The most basic RAG retrieval method. It takes the user's query, uses the `Embedder` to create a query embedding, and uses the `Database` to perform a single vector search.
-   **Components Used**: `Embedder`, `Database`.
-   **Pseudo-code**:
    ```python
    class VectorRetriever(Retriever):
        def __init__(self, embedder: Embedder, db: Database):
            self.embedder = embedder
            self.db = db

        async def retrieve(self, query: str) -> List[SearchResult]:
            query_embedding = self.embedder.embed(query)  # Embed the query text
            return await self.db.vector_search(collection_name="...", query_embedding=query_embedding)
    ```

### `HyDERetriever` (Hypothetical Document Embeddings)
-   **Strategy**: A more advanced technique that aims to improve retrieval by first generating a hypothetical answer to the user's query. It then embeds this richer, more detailed hypothetical answer instead of the potentially sparse original query.
-   **Components Used**: An LLM client (bring your own via LiteLLM or similar), `Embedder`, `Database`.
-   **Workflow**:
    1.  User Query -> LLM API -> Hypothetical Answer (string)
    2.  Hypothetical Answer -> `Embedder` -> Query Embedding
    3.  Query Embedding -> `Database.vector_search` -> Results
-   **Implementation Note**: Rather than creating an LLM abstraction, use established libraries like LiteLLM for unified API access. This keeps the framework focused on retrieval while enabling easy integration with any LLM provider.

### `HybridRetriever`
-   **Strategy**: Combines results from multiple retrieval methods, typically keyword-based (sparse) search and vector-based (dense) search. This can improve results by capturing both lexical and semantic relevance.
-   **Components Used**: `SparseRetriever` (e.g., a BM25 implementation), `VectorRetriever`, and optionally a reranking model.
-   **Workflow**:
    1.  Run a keyword search for the user's query to get a set of results.
    2.  Run a vector search for the user's query to get another set of results.
    3.  Combine the two result sets (merge and deduplicate).
    4.  (Optional) Use a reranking model (e.g., sentence-transformers cross-encoder) to re-order the combined list for maximum relevance.
-   **Reranking Note**: For reranking, use cross-encoder models from the `sentence-transformers` library rather than creating a custom abstraction. These models are specifically designed for this task and integrate easily.

### `BM25Retriever`
- **Strategy**: Implements the BM25 algorithm, a classical information retrieval method based on term frequency (TF-IDF). It excels at finding documents with exact keyword matches.
- **Components Used**: A search index like Whoosh or a database that supports BM25 (e.g., Elasticsearch, some PostgreSQL extensions).
- **Use Case**: A powerful baseline and a critical component for hybrid search.

This pluggable design allows new, state-of-the-art retrieval techniques to be easily integrated into the framework as they emerge.

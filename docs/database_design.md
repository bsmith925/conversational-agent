# Database Design

This document provides a detailed design for the `Database` abstraction. The `Database` component is responsible for the persistent storage, indexing, and retrieval of `DocumentChunk` objects.

## 1. Core Responsibility

The `Database` component is the foundation of the framework's memory. Its responsibilities are:
-   **Persistence**: To durably store `DocumentChunk` objects, including their content, metadata, and vector embeddings.
-   **Indexing**: To create and maintain efficient vector indices to enable fast similarity searches.
-   **Retrieval**: To execute vector searches and retrieve the most relevant document chunks based on a query embedding.

## 2. Abstraction

The `Database` interface is designed to be agnostic to the underlying database technology. It works with streams for ingestion and provides a clear, high-level method for searching.

```python
from abc import ABC, abstractmethod
from typing import Iterator, List
from ..models import DocumentChunk, SearchResult # Assuming Pydantic models

class Database(ABC):
    """
    Base class for all database/vector store implementations.
    """
    @abstractmethod
    async def connect(self):
        """Establish a connection to the database."""
        pass

    @abstractmethod
    async def disconnect(self):
        """Close the database connection."""
        pass
        
    @abstractmethod
    async def write_chunks(
        self, collection_name: str, chunks: Iterator[DocumentChunk]
    ) -> None:
        """
        Consumes an iterator of document chunks and efficiently writes them 
        to a specific collection in the database.
        """
        pass

    @abstractmethod
    async def vector_search(
        self, collection_name: str, query_embedding: List[float], top_k: int = 5
    ) -> List[SearchResult]:
        """
        Performs a vector similarity search in a specific collection and 
        returns the top_k most similar results.
        """
        pass
    
    @abstractmethod
    async def query(
        self, collection_name: str, query: str, params: dict = None
    ) -> List[SearchResult]:
        """
        Performs a general query on the database. This allows for custom
        filtering or retrieval logic beyond vector search.
        """
        pass
```

### The `collection_name` Parameter
The `collection_name` is a key concept. It acts as a namespace, allowing a single database instance to store chunks from different sources or with different embedding models. For example, you could have collections named `ada_002_chunks` and `bge_large_chunks` in the same database. The implementation details of how a collection is created (e.g., as a new table, a new schema, or just a metadata tag) are hidden within the concrete database class.

## 3. Collection Lifecycle Management

Collections in the framework are designed to be lightweight and flexible, with minimal management overhead.

### Implicit Creation
Collections are created implicitly on the first call to `write_chunks()`. When you write chunks to a collection name that doesn't exist, the database implementation automatically creates it. This eliminates the need for explicit setup steps and makes the API simpler.

### Naming Conventions
Collection names should be descriptive and include information about the embedding model used:
-   `docs_minilm_l6` - Documents embedded with the MiniLM-L6 model
-   `articles_ada_002` - Articles embedded with OpenAI's ada-002
-   `code_bge_large` - Code snippets embedded with BGE-Large

This naming strategy makes it easy to identify which embedding model was used, which is critical when querying because the query must be embedded with the same model.

### Multiple Collections and A/B Testing
The ability to maintain multiple collections enables powerful workflows:
-   **A/B Testing**: Embed the same documents with different models and compare retrieval quality
-   **Versioning**: Keep old embeddings while building new ones (`docs_v1`, `docs_v2`)
-   **Segmentation**: Separate collections for different document types or sources

### Implementation-Specific Behavior
-   **PostgreSQL**: Each collection is typically a separate table with its own vector index. The database can efficiently maintain many collections.
-   **SQLite**: Collections may be implemented as separate tables or as a single table with a collection column. Performance may degrade with many collections.

### Collection Cleanup
Collections are not automatically deleted. To remove a collection, use database-specific tools:
-   For PostgreSQL: `DROP TABLE collection_name;`
-   For SQLite: Use SQL commands or delete the database file for a full reset

The framework intentionally does not provide a delete method to prevent accidental data loss in production environments.

## 4. Proposed Implementations

The initial goal is to support both a production-grade and a lightweight, file-based vector store.

### `PostgresDatabase`
-   **Strategy**: Uses PostgreSQL with the `pgvector` extension.
-   **Use Case**: The primary, production-ready implementation. It offers the power of a full-featured relational database combined with efficient vector search. It can store metadata in structured columns, enabling powerful hybrid queries that filter on metadata *before* performing a vector search.
-   **Indexing**: Would internally manage the creation of HNSW or IVFFlat indexes on the vector column to ensure performance.
-   **Trade-off**: Requires a running PostgreSQL server, which adds operational overhead compared to a file-based solution.

### `SQLiteDatabase`
-   **Strategy**: Uses SQLite with a vector search extension like `sqlite-vec` or `sqlite-vss`.
-   **Use Case**: An excellent lightweight, serverless, and self-contained option for local development, testing, or smaller-scale applications. The entire database is a single file.
-   **Trade-off**: May not scale to the same level as a dedicated client-server database like PostgreSQL. Advanced metadata filtering can be less performant.

### Future Implementations
The abstraction makes it easy to add support for other vector stores in the future, such as:
-   `ChromaDatabase`
-   `WeaviateDatabase`
-   `PineconeDatabase`

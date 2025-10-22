# Modular Framework Design

This document outlines the architecture and design principles for building a flexible, modular, and enterprise-ready framework for Retrieval-Augmented Generation (RAG) and other conversational AI applications. It synthesizes a series of design discussions into a concrete technical blueprint.

## 1. Core Principles

The framework is built on a foundation of modern software engineering principles to ensure it is maintainable, scalable, and easy to extend.

-   **Modularity & Pluggability**: Every key component of the RAG pipeline (e.g., data storage, text embedding, retrieval logic) is an abstraction. Concrete implementations can be swapped out with no impact on the core application logic, enabling rapid experimentation and customization.
-   **Single Responsibility Principle (SOLID)**: Each class has one job. A database class only knows how to interact with a database; an embedding model only knows how to create embeddings. This separation of concerns is critical for maintainability.
-   **Non-Invasive Extensibility**: Cross-cutting concerns like observability are not hardcoded into the core components. Instead, they are applied externally using decorators, ensuring that core logic remains clean and that features like monitoring can be optional.
-   **Performance & Scalability**: The framework is designed from the ground up to handle large volumes of data efficiently, primarily through stream processing to maintain a low and predictable memory footprint.

## 2. Core Components & Abstractions

The framework is composed of several key abstractions that represent the stages of a RAG pipeline.

![Core Components](https://i.imgur.com/your-image-url.png)  <!-- Placeholder for a diagram -->

### Core Data Models

These Pydantic models are the data structures that flow between the components. Defining them clearly is essential for ensuring a consistent data contract.

#### `Document`
A `Document` represents a single piece of raw content before it has been processed.

```python
from typing import Dict, Any, Optional
from pydantic import BaseModel

class Document(BaseModel):
    content: str  # The full text content
    source: str   # Identifier for the document (file path, URL, etc.)
    metadata: Optional[dict] = None  # Additional metadata (creation date, author, etc.)
```

The `source` field acts as the document identifier, typically containing the file path, URL, or other unique reference to where the document originated.

#### `DocumentChunk`
A `DocumentChunk` is a segment of a `Document` and is the primary unit of storage and retrieval.

```python
from typing import List

class DocumentChunk(BaseModel):
    content: str  # The text content of this chunk
    source: str   # Inherited from parent document
    chunk_index: int  # Position of this chunk within the parent document
    metadata: Optional[dict] = None  # Metadata from parent plus chunk-specific info
    embedding: Optional[List[float]] = None  # Populated by the Embedder
```

The `chunk_index` field provides ordering information, allowing chunks from the same source to be reconstructed or referenced in sequence.

#### `SearchResult`
A `SearchResult` represents a chunk that has been retrieved and scored for relevance.

```python
class SearchResult(BaseModel):
    content: str  # The retrieved chunk content
    source: str   # Source document identifier
    similarity: float  # The relevance score from the search (0.0 to 1.0)
    metadata: Optional[dict] = None  # Metadata from the chunk
```

### Abstractions

#### `TextSplitter`
-   **Responsibility**: To break down a large document into smaller, processable text chunks.
-   **Interface**:
    ```python
    from abc import ABC, abstractmethod
    from typing import Iterator

    class TextSplitter(ABC):
        @abstractmethod
        def iter_chunks(self, document: Document) -> Iterator[DocumentChunk]:
            """
            Takes a document and yields a stream of DocumentChunks.
            """
            pass
    ```
-   **[Detailed Design](./text_splitter_design.md)**

#### `Embedder`
-   **Responsibility**: To convert text into a vector embedding. It handles its own batching logic internally for efficiency.
-   **Interface**:
    ```python
    class Embedder(ABC):
        @abstractmethod
        def iter_embed(self, chunks: Iterator[DocumentChunk]) -> Iterator[DocumentChunk]:
            """
            Consumes an iterator of chunks, embeds them, and yields them
            back with the 'embedding' field populated.
            """
            pass
    ```
-   **[Detailed Design](./embedder_design.md)**

#### `Database`
-   **Responsibility**: To store, index, and retrieve document chunks.
-   **Interface**:
    ```python
    class Database(ABC):
        @abstractmethod
        async def connect(self): ...

        @abstractmethod
        async def disconnect(self): ...
            
        @abstractmethod
        async def write_chunks(
            self, collection_name: str, chunks: Iterator[DocumentChunk]
        ) -> None:
            """Consumes an iterator of chunks and writes them to a collection."""
            pass

        @abstractmethod
        async def vector_search(
            self, collection_name: str, query_embedding: List[float], top_k: int = 5
        ) -> List[SearchResult]:
            """Performs a vector similarity search in a collection."""
            pass
    ```
-   **[Detailed Design](./database_design.md)**

#### `Retriever`
-   **Responsibility**: To orchestrate the process of finding relevant documents for a given query. This component uses the other abstractions to execute a specific retrieval strategy.
-   **Interface**:
    ```python
    class Retriever(ABC):
        @abstractmethod
        async def retrieve(self, query: str) -> List[SearchResult]:
            """
            Takes a user query and returns a list of relevant search results.
            """
            pass
    ```
    -   **Implementations**: `VectorRetriever`, `BM25Retriever`, `HybridRetriever`, `HyDERetriever`.
-   **[Detailed Design](./retriever_design.md)**

## 3. Memory-Efficient Stream Processing

To handle enterprise-scale datasets without running out of memory, the entire ingestion pipeline is built on Python generators and iterators.

### Pipeline Flow

Data flows from one component to the next as a stream, meaning the full dataset is never loaded into memory at once.

```python
def run_ingestion(
    loader: DocumentLoader,
    splitter: TextSplitter,
    embedder: Embedder,
    db: Database,
    collection_name: str
):
    # 1. Loader yields documents one by one
    document_stream = loader.lazy_load()

    # 2. Splitter consumes docs and yields chunks
    def split_stream(docs_stream):
        for doc in docs_stream:
            yield from splitter.iter_chunks(doc)
    chunk_stream = split_stream(document_stream)

    # 3. Embedder consumes chunks, batches internally, and yields embedded chunks
    embedded_chunk_stream = embedder.iter_embed(chunk_stream)

    # 4. Database consumes the final stream and writes to storage
    await db.write_chunks(collection_name, embedded_chunk_stream)
```

### Trade-offs and Risks

-   **Benefit**: The memory footprint is determined by the size of a single batch, not the entire dataset. This allows the framework to process terabytes of data on a machine with limited RAM.
-   **Risk**: A "Giant Single Document." If a loader reads a multi-gigabyte file entirely into memory to create one `Document` object, the pipeline will fail at the start.
-   **Mitigation**: For extreme cases, `DocumentLoaders` must be designed to stream content from large files, and `TextSplitters` must be able to consume those streams.
-   **Risk**: Improper implementation. A component that accidentally converts the iterator to a list (e.g., `all_chunks = list(chunks)`) will break the streaming contract and cause an OOM error. This must be guarded against with clear documentation and code reviews.

## 4. Async/Sync Design Patterns

The framework uses a deliberate mix of synchronous and asynchronous patterns, optimized for both performance and simplicity.

### When to Use Async

**I/O-bound operations use async/await:**
-   **Database operations**: All `Database` methods (`connect()`, `disconnect()`, `write_chunks()`, `vector_search()`, `query()`) are async because they involve network I/O or disk operations that can benefit from concurrency.
-   **External API calls**: When embedders or retrievers call external APIs (e.g., OpenAI, Cohere), these operations should be async to avoid blocking.
-   **Network operations**: Any component that makes HTTP requests or communicates over a network should use async.

### When to Use Sync

**CPU-bound operations and stream processing remain synchronous:**
-   **TextSplitter**: The `iter_chunks()` method is synchronous. Text splitting is CPU-bound and uses generators for memory efficiency, not concurrency.
-   **Embedder**: The `embed()` and `iter_embed()` methods are synchronous. Local embedding models (like sentence-transformers) are CPU/GPU-bound operations that don't benefit from async in Python's threading model.
-   **Stream processing**: Generators and iterators remain synchronous for simplicity. The streaming pipeline is about memory efficiency, not concurrent execution.

### The Rationale

This design keeps the framework simple while enabling performance where it matters:

1. **Stream processing is inherently sequential** - Documents flow through the pipeline one by one, so async doesn't help here.
2. **Async at boundaries** - Database writes and API calls are where async provides real benefits through I/O concurrency.
3. **Simplicity** - Mixing async iterators (`AsyncIterator`) with sync iterators would complicate the codebase without meaningful performance gains for the core ingestion pipeline.

### The Pattern in Practice

Async operations happen at the pipeline boundaries:

```python
async def run_ingestion(loader, splitter, embedder, db, collection_name):
    # Synchronous stream processing
    document_stream = loader.lazy_load()
    chunk_stream = (chunk for doc in document_stream for chunk in splitter.iter_chunks(doc))
    embedded_stream = embedder.iter_embed(chunk_stream)
    
    # Async operation at the boundary
    await db.write_chunks(collection_name, embedded_stream)
```

For retrieval, the async pattern is more visible:

```python
async def retrieve(query: str, embedder: Embedder, db: Database):
    # Sync: Embed the query (CPU-bound)
    query_embedding = embedder.embed(query)
    
    # Async: Search the database (I/O-bound)
    results = await db.vector_search("collection", query_embedding, top_k=5)
    
    return results
```

This pattern ensures efficient I/O operations while keeping the core data processing pipeline straightforward.

## 5. Pluggable Observability

For an enterprise setting, observability is non-negotiable. However, it should also be optional to avoid overhead for lightweight use cases. This is achieved via a non-invasive instrumentation pattern using decorators.

### Strategy: The `wrapt` Decorator

Instead of writing manual wrapper classes for every component, we use a single, generic class decorator powered by the `wrapt` library. This decorator can be applied to any class to automatically wrap all of its public methods with observability logic (traces, metrics, logs).

**Generic Instrumentor Code:**
```python
import wrapt
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

def instrument_class(wrapped_class):
    for name, member in wrapped_class.__dict__.items():
        if not name.startswith('_') and callable(member):
            wrapt.patch_function_wrapper(
                wrapped_class, 
                name, 
                _create_span_wrapper(name)
            )
    return wrapped_class

def _create_span_wrapper(method_name: str):
    async def _span_wrapper(wrapped_func, instance, args, kwargs):
        component_name = instance.__class__.__name__.lower()
        span_name = f"{component_name}.{method_name}"
        with tracer.start_as_current_span(span_name) as span:
            span.set_attribute("class.name", instance.__class__.__name__)
            span.set_attribute("method.name", method_name)
            return await wrapped_func(*args, **kwargs)
    return _span_wrapper
```

### Applying Instrumentation via a Factory

A factory function reads a configuration flag to decide whether to apply the decorator before instantiating the class.

```python
from .core.config import settings
from .database.postgres import Postgres
from .observability.decorators import instrument_class

def get_database() -> Database:
    db_class = Postgres

    if settings.OBSERVABILITY_ENABLED:
        db_class = instrument_class(db_class)

    return db_class(connection_details=...)
```

### Hybrid Tracing: Auto + Manual Spans

The automatic instrumentation provided by the decorator can be seamlessly combined with manual, fine-grained spans within a method. The OpenTelemetry tracer is context-aware and will automatically nest the manual spans as children of the automatic one.

**Example:**
```python
class Postgres(Database):
    async def add_chunks(self, ...):
        # The decorator has already created a parent 'postgres.add_chunks' span.

        # Manually trace a specific internal step
        with tracer.start_as_current_span("db.prepare_data") as prep_span:
            # ... preparation logic ...

        # Manually trace the database execution
        with tracer.start_as_current_span("db.execute_copy") as exec_span:
            # ... database call ...
```

This hybrid approach provides the best of both worlds: broad, automatic coverage with zero effort, and the ability to add surgical detail where needed.

## 6. Centralized Configuration with Pydantic

To manage the complexity of configuring different component implementations and their parameters, the framework will adopt a centralized configuration strategy using the `pydantic-settings` library.

### Strategy

A single `Settings` object will be created, loading its values from environment variables or a `.env` file. This allows for declarative pipeline configuration.

**Example `settings.py`:**
```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Component Selection
    TEXT_SPLITTER_TYPE: str = "recursive" # or "semantic"
    EMBEDDER_TYPE: str = "sentence_transformer" # or "openai"
    DATABASE_TYPE: str = "sqlite" # or "postgres"

    # Parameters for specific components
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    EMBEDDER_MODEL_NAME: str = "all-MiniLM-L6-v2"
    DATABASE_URL: str = "sqlite:///./app.db"
    OBSERVABILITY_ENABLED: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
```

### Applying Configuration via a Factory

Factories will use the `settings` object to dynamically instantiate the correct components. This decouples the application logic from the configuration.

```python
# Example factory for the database
from .core.config import settings
from .database.postgres import PostgresDatabase
from .database.sqlite import SQLiteDatabase

def get_database() -> Database:
    if settings.DATABASE_TYPE == "postgres":
        db_class = PostgresDatabase
    else:
        db_class = SQLiteDatabase

    # Apply instrumentation if enabled
    if settings.OBSERVABILITY_ENABLED:
        db_class = instrument_class(db_class)

    return db_class(connection_string=settings.DATABASE_URL)
```

This approach provides a single source of truth for configuration, makes it easy to swap implementations, and improves reproducibility for both deployment and evaluation.

### Bring Your Own LLM and Reranker

The framework intentionally focuses on the core ingestion and retrieval primitives (loading, splitting, embedding, storing, and vector search). For higher-level concerns like LLM-based generation and reranking, the framework adopts a "bring your own" philosophy, encouraging composition with established, specialized libraries.

#### Recommended Integration Libraries

-   **LiteLLM**: Provides a unified interface for calling 100+ LLMs (OpenAI, Anthropic, Cohere, local models, etc.) with a single API. Perfect for LLM-based features like HyDE (hypothetical document generation) or answer generation.
-   **DSPy**: Offers declarative prompting and optimization for LLM-based pipelines. Use DSPy to define and optimize retrieval-augmented generation workflows.
-   **sentence-transformers**: Includes cross-encoder models that are excellent for reranking search results. These models can be integrated into retriever implementations for improved relevance.

#### The Composability Principle

Rather than building yet another LLM abstraction or reranker interface, the framework:
1. **Stays minimal**: Focuses on what makes RAG systems unique (vector storage, retrieval strategies, chunking).
2. **Embraces existing tools**: Uses proven libraries for LLM access and prompt engineering.
3. **Enables composition**: Makes it easy to combine framework components with external tools.

#### Example Integration Patterns

Developers can compose the framework's retrievers with external libraries:

```python
from your_framework.retrieval import VectorRetriever
from litellm import completion
import dspy

# Simple RAG with LiteLLM
retriever = VectorRetriever(embedder, db)
results = await retriever.retrieve(query)
context = "\n".join([r.content for r in results])

response = completion(
    model="gpt-4",
    messages=[
        {"role": "system", "content": f"Answer based on: {context}"},
        {"role": "user", "content": query}
    ]
)

# Or use DSPy for more sophisticated pipelines
class RAG(dspy.Module):
    def __init__(self, retriever):
        self.retriever = retriever
        self.generate = dspy.ChainOfThought("context, question -> answer")
    
    def forward(self, question):
        context = self.retriever.retrieve(question)
        return self.generate(context=context, question=question)
```

See the `/examples` directory for complete integration examples demonstrating how to combine framework components with LiteLLM, DSPy, and reranking models.

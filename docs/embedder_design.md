# Embedder Design

This document provides a detailed design for the `Embedder` abstraction. The `Embedder`'s responsibility is to take a stream of `DocumentChunk` objects and enrich them with vector embeddings.

## 1. Core Responsibility

The `Embedder` is the bridge between the textual world of document chunks and the mathematical world of vector space. Its core jobs are:
-   **Vectorization**: To convert the `content` of each `DocumentChunk` into a high-dimensional vector.
-   **Efficiency**: To perform this vectorization as efficiently as possible, typically by processing chunks in batches to maximize the throughput of the underlying embedding model (whether local or API-based).

## 2. Abstraction

The `Embedder` interface provides two complementary methods: one for embedding single queries and one for batch processing during ingestion.

```python
from abc import ABC, abstractmethod
from typing import Iterator, List
from ..models import DocumentChunk # Assuming a Pydantic model

class Embedder(ABC):
    """
    Base class for all embedding strategies.
    """
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """
        Embeds a single text string and returns the embedding vector.
        Used primarily at query time for retrieval.
        """
        pass
    
    @abstractmethod
    def iter_embed(self, chunks: Iterator[DocumentChunk]) -> Iterator[DocumentChunk]:
        """
        Consumes an iterator of DocumentChunks, embeds them (using internal
        batching), and yields the chunks back with the 'embedding' field populated.
        Used during ingestion pipeline for batch processing.
        """
        pass
```

### When to Use Each Method

-   **`embed(text: str)`**: Use for single text embedding at query time. This is synchronous and returns immediately with a single embedding vector. Perfect for retrieval operations where you need to embed a user's query.
-   **`iter_embed(chunks: Iterator[DocumentChunk])`**: Use for batch processing during ingestion. This method handles its own internal batching for efficiency and works with streams to maintain memory efficiency.

## 3. Proposed Implementations

The framework should support a variety of embedding models to allow for trade-offs between cost, performance, and quality.

### `SentenceTransformerEmbedder`
-   **Strategy**: Uses the popular `sentence-transformers` library to run local, open-source embedding models.
-   **Configuration**: `model_name` (e.g., `'all-MiniLM-L6-v2'`), `batch_size`, `device` (e.g., `'cpu'`, `'cuda'`).
-   **Use Case**: A powerful, free, and private option for generating high-quality embeddings. The default choice for getting started.

### `OpenAIEmbedder`
-   **Strategy**: Uses the OpenAI API to generate embeddings (e.g., `text-embedding-ada-002` or newer models).
-   **Configuration**: `api_key`, `model_name`, `batch_size`.
-   **Trade-off**: High quality and simple to use, but incurs API costs and sends data externally.

### `CohereEmbedder`
-   **Strategy**: Uses the Cohere API for embeddings. Offers models with different profiles (e.g., for retrieval vs. classification).
-   **Configuration**: `api_key`, `model_name`, `batch_size`, `input_type`.
-   **Trade-off**: Similar to OpenAI; provides access to another family of powerful proprietary models.

## 4. Internal Batching Logic

The key to an efficient `Embedder` is its internal batching in the `iter_embed` method. The `embed()` method provides the core embedding functionality, and `iter_embed()` builds on top of it to handle streaming with efficient batching.

Here is a simplified pseudo-code example of how these methods work together:

```python
# Inside a concrete Embedder implementation (e.g., SentenceTransformerEmbedder)
def embed(self, text: str) -> List[float]:
    """Core embedding method - embeds a single text."""
    return self._model.encode(text).tolist()

def iter_embed(self, chunks: Iterator[DocumentChunk]) -> Iterator[DocumentChunk]:
    """Batch processing wrapper that uses embed() internally."""
    batch_size = self.batch_size
    batch = []

    for chunk in chunks:
        batch.append(chunk)
        if len(batch) >= batch_size:
            # When the batch is full, process it using the model's batch encoding
            texts_to_embed = [c.content for c in batch]
            embeddings = self._model.encode(texts_to_embed)  # Batch embedding call

            # Yield the processed chunks
            for i, chunk_in_batch in enumerate(batch):
                chunk_in_batch.embedding = embeddings[i].tolist()
                yield chunk_in_batch
            
            # Clear the batch
            batch = []

    # Process any remaining chunks in the last, smaller batch
    if batch:
        texts_to_embed = [c.content for c in batch]
        embeddings = self._model.encode(texts_to_embed)
        for i, chunk_in_batch in enumerate(batch):
            chunk_in_batch.embedding = embeddings[i].tolist()
            yield chunk_in_batch
```

Note that while `embed()` handles single texts, the implementation can optimize batch operations in `iter_embed()` by calling the model's native batch encoding directly, rather than calling `embed()` repeatedly. This maintains the clean interface while allowing for maximum performance.

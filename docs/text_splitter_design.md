# TextSplitter Design

This document provides a detailed design for the `TextSplitter` abstraction and its various implementations. The `TextSplitter` is responsible for breaking down a large `Document` into a stream of smaller `DocumentChunk` objects.

## 1. Core Responsibility

The primary goal of the `TextSplitter` is to manage the critical trade-off between semantic context and retrieval precision.
-   **Small chunks** are more precise and less noisy, but may lack the surrounding context needed to fully answer a question.
-   **Large chunks** retain more context, but can introduce noise and dilute the semantic meaning of the vector embedding, leading to less relevant search results.

The `TextSplitter` abstraction allows the framework to support multiple chunking strategies to manage this trade-off effectively.

## 2. Abstraction

The `TextSplitter` is defined by a simple, stream-based interface to ensure memory efficiency.

```python
from abc import ABC, abstractmethod
from typing import Iterator
from ..models import Document, DocumentChunk # Assuming Pydantic models

class TextSplitter(ABC):
    """
    Base class for all text splitting strategies.
    """
    @abstractmethod
    def iter_chunks(self, document: Document) -> Iterator[DocumentChunk]:
        """
        Takes a single Document and yields a stream of DocumentChunk objects.
        This generator-based approach ensures that large documents can be
        processed without loading all chunks into memory.
        """
        pass
```

## 3. Proposed Implementations

The framework should include several out-of-the-box implementations to cover common use cases.

### `RecursiveCharacterTextSplitter`
-   **Strategy**: This is a robust, general-purpose splitter. It attempts to split text on a prioritized list of separators (e.g., `\n\n`, `\n`, ` `, ``) until the chunks are under a specified size.
-   **Configuration**: `chunk_size`, `chunk_overlap`.
-   **Use Case**: The default choice for unstructured text.

### `SemanticTextSplitter`
-   **Strategy**: A more advanced approach that uses an embedding model to find semantic breakpoints in the text (e.g., where the topic changes significantly). This often results in more coherent, context-aware chunks. A prime example of this strategy is the method described in the "Semantic Splitting with WordLlama" article. The core algorithm involves three stages:
    1.  **Initial Split & Coalesce**: The text is first broken into small units (e.g., sentences or lines). These small units are then intelligently merged (`constrained_coalesce`, `reverse_merge`) to clean up fragments and create consistently-sized initial segments. This pre-processing step avoids having to embed a huge number of tiny, meaningless text snippets.
    2.  **Embed & Compare**: An efficient embedding model is used to generate vectors for these initial segments. The semantic similarity between adjacent segments is then calculated, often using a sliding window approach (`windowed_cross_similarity`) to keep the computation localized and fast.
    3.  **Reconstruct**: The algorithm identifies "local minima" in the similarity scores—points where the semantic topic appears to shift significantly. These minima are treated as natural boundaries. The initial segments are then coalesced into final chunks, respecting these semantic boundaries while building up to a target chunk size.
-   **Configuration**: 
    -   `embedder`: An efficient embedding model to provide sentence embeddings for comparison.
    -   `target_size`: The desired final size of the chunks in characters or tokens.
    -   Similarity analysis parameters (e.g., `similarity_threshold`, `window_size` for similarity calculation, `poly_order` for smoothing filters like Savitzky-Golay).
-   **Trade-off**: More computationally expensive than character-based splitting due to the embedding and analysis steps. However, it is significantly faster than using a full-blown LLM for splitting and promises higher semantic coherence in the final chunks, which is crucial for high-quality retrieval.

### `MarkdownTextSplitter`
-   **Strategy**: A specialized splitter that respects the structure of Markdown documents. It will attempt to split along headers, code blocks, lists, and paragraphs.
-   **Configuration**: `chunk_size`.
-   **Use Case**: Ideal for processing documentation, README files, or knowledge bases written in Markdown.

### `TokenTextSplitter`
-   **Strategy**: Splits text based on a token count, as determined by a specific tokenizer (e.g., from `tiktoken` for OpenAI models). This is crucial for aligning with the context window and pricing model of certain LLMs.
-   **Configuration**: `tokenizer`, `max_tokens`, `overlap_tokens`.
-   **Use Case**: Essential when working with models that have strict token limits.

## 4. Integration in the Pipeline

The `TextSplitter` is the second stage in the ingestion pipeline, consuming `Document` objects and producing a stream of `DocumentChunk` objects that are then passed to the `Embedder`.

```python
# ... inside ingestion pipeline ...

document_stream: Iterator[Document] = loader.lazy_load()
splitter: TextSplitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)

def split_stream(docs: Iterator[Document]) -> Iterator[DocumentChunk]:
    for doc in docs:
        yield from splitter.iter_chunks(doc)

chunk_stream = split_stream(document_stream)
# ... pass chunk_stream to the Embedder ...
```

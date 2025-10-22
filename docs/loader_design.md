# Loader Design

This document provides a detailed design for the `DocumentLoader` abstraction. The `DocumentLoader` is the critical first step in the ingestion pipeline, responsible for loading raw data from various sources and presenting it as a stream of `Document` objects.

## 1. Core Responsibility

The primary responsibility of the `DocumentLoader` is to abstract the data loading process and, most importantly, to act as the starting point for the framework's memory-efficient stream processing. It must be able to handle sources of any size without loading them entirely into memory.

-   **Source Abstraction**: To provide a consistent interface for loading data from different sources (e.g., file system, web pages, APIs).
-   **Stream Production**: To produce a stream (`Iterator`) of `Document` objects, enabling the downstream components (`TextSplitter`, `Embedder`, etc.) to process large datasets without exhausting system memory.

This component directly mitigates the "Giant Single Document" risk identified in the `framework_design.md`.

## 2. Abstraction

The `DocumentLoader` interface is designed around lazy loading to enforce the streaming contract.

```python
from abc import ABC, abstractmethod
from typing import Iterator
from ..models import Document # Assuming a Pydantic model

class DocumentLoader(ABC):
    """
    Base class for all data loading strategies.
    """
    @abstractmethod
    def lazy_load(self) -> Iterator[Document]:
        """
        Loads data from the source and yields a stream of Document objects.
        This generator-based approach ensures that large datasets can be
        processed without loading all documents into memory at once.
        """
        pass
```

## 3. Proposed Implementations

### `FileSystemLoader`
-   **Strategy**: This loader will be designed to traverse a directory structure, identify files of interest (e.g., `.txt`, `.md`, `.pdf`), and load them one by one.
-   **Configuration**: `path` (file or directory), `glob_pattern` (e.g., `**/*.md`), `recursive` (boolean).
-   **Streaming for Large Files**: For very large text-based files, the `FileSystemLoader` should be capable of creating a single `Document` object whose content is an iterator over the file's lines, preventing the file content itself from being loaded into memory all at once. This moves the streaming responsibility even further down the chain to the `TextSplitter`.
-   **Use Case**: The most common loader for processing local document collections.

### `WebLoader`
-   **Strategy**: Loads content from a list of URLs. It would fetch the HTML content of each page.
-   **Configuration**: `urls` (List of strings).
-   **Use Case**: For ingesting content from websites, blogs, or documentation portals. For simple cases, it might use a library like `requests` and `BeautifulSoup` to extract the main text content.
-   **Advanced Use Case (Crawling)**: A more advanced version could act as a simple crawler, starting from a base URL and discovering and loading linked pages up to a certain depth.

### `PdfLoader`
-   **Strategy**: Specifically handles PDF files. It uses a library like `pypdf` to extract text content from each page.
-   **Configuration**: `file_path`.
-   **Streaming**: Each page of the PDF can be yielded as a separate `Document` object, with metadata indicating the page number. This naturally breaks up a large PDF into a stream of smaller documents.

## 4. Integration in the Pipeline

The `DocumentLoader` is the head of the ingestion pipeline:

```python
# ... inside ingestion pipeline ...

# The loader is instantiated for a specific source
loader: DocumentLoader = FileSystemLoader(path="./my_docs", glob_pattern="**/*.md")

# The lazy_load method kicks off the stream
document_stream: Iterator[Document] = loader.lazy_load()

# The stream is then passed to the splitter
chunk_stream = split_stream(document_stream) # (See framework_design.md)

# ... and so on
```

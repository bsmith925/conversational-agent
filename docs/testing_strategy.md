# Testing Strategy

This document outlines the comprehensive testing strategy for the modular RAG framework. A well-tested framework ensures reliability, facilitates refactoring, and provides confidence when adding new features.

## 1. Testing Pyramid

The framework follows the standard testing pyramid with appropriate emphasis at each level:

```
        /\
       /  \        E2E Tests (Few)
      /----\       - Full pipeline integration
     /      \      - Performance benchmarks
    /--------\     
   / Integration \  Integration Tests (Some)
  /--------------\  - Component interactions
 /                \ - Database + Embedder
/------------------\
    Unit Tests       Unit Tests (Many)
                     - Individual components
                     - Mock dependencies
```

## 2. Unit Testing

Unit tests verify individual components in isolation with mocked dependencies. They should be fast, deterministic, and focused on a single behavior.

### Testing Abstract Base Classes

Verify that abstract interfaces are well-designed by testing with mock implementations:

```python
# tests/embedder/test_base.py
from abc import ABC
from src.embedder.base import Embedder
from src.models import DocumentChunk

class MockEmbedder(Embedder):
    """Minimal mock for testing the interface."""
    
    def embed(self, text: str) -> List[float]:
        # Return a deterministic embedding
        return [0.1] * 384
    
    def iter_embed(self, chunks: Iterator[DocumentChunk]) -> Iterator[DocumentChunk]:
        for chunk in chunks:
            chunk.embedding = self.embed(chunk.content)
            yield chunk

def test_embedder_interface():
    """Test that the Embedder interface contract works as expected."""
    embedder = MockEmbedder()
    
    # Test single embedding
    embedding = embedder.embed("test text")
    assert isinstance(embedding, list)
    assert all(isinstance(x, float) for x in embedding)
    
    # Test iterator
    chunks = [
        DocumentChunk(content="chunk 1", source="test", chunk_index=0),
        DocumentChunk(content="chunk 2", source="test", chunk_index=1),
    ]
    
    embedded = list(embedder.iter_embed(iter(chunks)))
    assert len(embedded) == 2
    assert all(c.embedding is not None for c in embedded)
```

### Testing Concrete Implementations

Test each concrete implementation with realistic scenarios:

```python
# tests/embedder/test_sentence_transformer.py
import pytest
from src.embedder.sentence_transformer import SentenceTransformerEmbedder
from src.models import DocumentChunk

@pytest.fixture
def embedder():
    """Fixture providing a real embedder instance."""
    return SentenceTransformerEmbedder(
        model_name="all-MiniLM-L6-v2",
        batch_size=4
    )

def test_embed_single_text(embedder):
    """Test embedding a single piece of text."""
    embedding = embedder.embed("This is a test sentence.")
    
    assert isinstance(embedding, list)
    assert len(embedding) == 384  # MiniLM-L6 embedding dimension
    assert all(isinstance(x, float) for x in embedding)

def test_embed_empty_text(embedder):
    """Test that empty text is handled gracefully."""
    embedding = embedder.embed("")
    assert isinstance(embedding, list)
    assert len(embedding) == 384

def test_iter_embed_batching(embedder):
    """Test that batching works correctly."""
    chunks = [
        DocumentChunk(content=f"Chunk {i}", source="test", chunk_index=i)
        for i in range(10)
    ]
    
    embedded_chunks = list(embedder.iter_embed(iter(chunks)))
    
    assert len(embedded_chunks) == 10
    for i, chunk in enumerate(embedded_chunks):
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 384
        assert chunk.chunk_index == i

def test_embedding_consistency(embedder):
    """Test that the same text produces the same embedding."""
    text = "Consistency test"
    emb1 = embedder.embed(text)
    emb2 = embedder.embed(text)
    
    # Should be identical (within floating point precision)
    assert len(emb1) == len(emb2)
    for a, b in zip(emb1, emb2):
        assert abs(a - b) < 1e-6
```

### Using Test Fixtures

Create reusable fixtures for common test data:

```python
# tests/conftest.py
import pytest
from src.models import Document, DocumentChunk

@pytest.fixture
def sample_document():
    """Provide a sample document for testing."""
    return Document(
        content="This is a test document. It has multiple sentences. "
                "We use it for testing text splitting and embedding.",
        source="test_doc.txt",
        metadata={"author": "Test Author", "date": "2024-01-01"}
    )

@pytest.fixture
def sample_chunks():
    """Provide sample chunks for testing."""
    return [
        DocumentChunk(
            content="First chunk of text.",
            source="test.txt",
            chunk_index=0,
            metadata={"topic": "intro"}
        ),
        DocumentChunk(
            content="Second chunk of text.",
            source="test.txt",
            chunk_index=1,
            metadata={"topic": "body"}
        ),
    ]

@pytest.fixture
def sample_embeddings():
    """Provide deterministic sample embeddings."""
    return [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
    ]
```

## 3. Integration Testing

Integration tests verify that components work correctly together. These tests use real implementations but may use lightweight alternatives (e.g., SQLite instead of PostgreSQL).

### Testing Component Interactions

```python
# tests/integration/test_ingestion_pipeline.py
import pytest
import tempfile
from src.splitter.recursive import RecursiveCharacterTextSplitter
from src.embedder.sentence_transformer import SentenceTransformerEmbedder
from src.database.sqlite import SQLiteDatabase
from src.models import Document

@pytest.fixture
async def db():
    """Provide a temporary SQLite database."""
    with tempfile.NamedTemporaryFile(suffix=".db") as f:
        db = SQLiteDatabase(database_path=f.name)
        await db.connect()
        yield db
        await db.disconnect()

@pytest.mark.asyncio
async def test_full_ingestion_pipeline(db):
    """Test the complete ingestion pipeline from document to storage."""
    # Setup components
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    embedder = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2", batch_size=2)
    
    # Create test document
    document = Document(
        content="This is a test document. " * 50,  # Long enough to split
        source="test.txt",
        metadata={"category": "test"}
    )
    
    # Run the pipeline
    chunks = splitter.iter_chunks(document)
    embedded_chunks = embedder.iter_embed(chunks)
    
    await db.write_chunks("test_collection", embedded_chunks)
    
    # Verify data was written
    query_embedding = embedder.embed("test document")
    results = await db.vector_search("test_collection", query_embedding, top_k=5)
    
    assert len(results) > 0
    assert all(r.source == "test.txt" for r in results)
    assert all(0.0 <= r.similarity <= 1.0 for r in results)
```

### Testing Retrieval Pipeline

```python
# tests/integration/test_retrieval_pipeline.py
@pytest.mark.asyncio
async def test_retrieval_accuracy(db, embedder):
    """Test that retrieval returns relevant results."""
    # Ingest test documents with known content
    documents = [
        Document(content="Python is a programming language", source="python.txt"),
        Document(content="JavaScript is used for web development", source="js.txt"),
        Document(content="SQL is a database query language", source="sql.txt"),
    ]
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
    
    for doc in documents:
        chunks = splitter.iter_chunks(doc)
        embedded_chunks = embedder.iter_embed(chunks)
        await db.write_chunks("test_docs", embedded_chunks)
    
    # Query and verify results
    query = "What programming language is used for web development?"
    query_embedding = embedder.embed(query)
    results = await db.vector_search("test_docs", query_embedding, top_k=1)
    
    assert len(results) == 1
    # The top result should be about JavaScript
    assert "JavaScript" in results[0].content
```

## 4. Contract Testing

Contract tests ensure that all implementations of an abstract interface satisfy the expected behavior. These are particularly important for the framework's pluggability.

### Testing Interface Contracts

```python
# tests/database/test_database_contract.py
import pytest
from src.database.sqlite import SQLiteDatabase
from src.database.postgres import PostgresDatabase
from src.models import DocumentChunk

# Parameterize tests to run against all database implementations
@pytest.fixture(params=["sqlite", "postgres"])
async def database(request):
    """Provide each database implementation for contract testing."""
    if request.param == "sqlite":
        db = SQLiteDatabase(database_path=":memory:")
    elif request.param == "postgres":
        db = PostgresDatabase(connection_string=os.getenv("TEST_POSTGRES_URL"))
    else:
        raise ValueError(f"Unknown database: {request.param}")
    
    await db.connect()
    yield db
    await db.disconnect()

@pytest.mark.asyncio
async def test_database_write_and_search_contract(database):
    """All database implementations must support write and search."""
    # Create test chunks with embeddings
    chunks = [
        DocumentChunk(
            content="test content",
            source="test.txt",
            chunk_index=0,
            embedding=[0.1, 0.2, 0.3, 0.4]
        )
    ]
    
    # Write chunks
    await database.write_chunks("test_collection", iter(chunks))
    
    # Search should return the chunk
    results = await database.vector_search(
        "test_collection",
        query_embedding=[0.1, 0.2, 0.3, 0.4],
        top_k=1
    )
    
    assert len(results) == 1
    assert results[0].content == "test content"
```

### Property-Based Testing

Use property-based testing to verify invariants across many randomized inputs:

```python
# tests/splitter/test_splitter_properties.py
from hypothesis import given, strategies as st
from src.splitter.recursive import RecursiveCharacterTextSplitter
from src.models import Document

@given(st.text(min_size=1, max_size=10000))
def test_splitter_preserves_content(text):
    """Property: Concatenating chunks should reconstruct original text."""
    if not text.strip():
        return  # Skip empty text
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
    document = Document(content=text, source="test.txt")
    
    chunks = list(splitter.iter_chunks(document))
    
    # All chunks should be non-empty
    assert all(c.content.strip() for c in chunks)
    
    # Concatenating should give back the original (without overlap)
    reconstructed = "".join(c.content for c in chunks)
    # May have whitespace differences, so normalize
    assert reconstructed.strip() == text.strip()

@given(st.text(min_size=100, max_size=10000), st.integers(min_value=50, max_value=500))
def test_chunk_size_bounds(text, chunk_size):
    """Property: Chunks should respect size constraints."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=20)
    document = Document(content=text, source="test.txt")
    
    chunks = list(splitter.iter_chunks(document))
    
    for chunk in chunks:
        # Chunks should not wildly exceed the target size
        # (allow some flexibility for word boundaries)
        assert len(chunk.content) <= chunk_size * 1.5
```

## 5. Performance Testing

Performance tests ensure the framework meets efficiency requirements and catch performance regressions.

### Benchmark Embedding Throughput

```python
# tests/performance/test_embedder_performance.py
import time
import pytest
from src.embedder.sentence_transformer import SentenceTransformerEmbedder
from src.models import DocumentChunk

@pytest.fixture
def large_chunk_set():
    """Generate a large set of chunks for performance testing."""
    return [
        DocumentChunk(
            content=f"This is test chunk number {i} with some content.",
            source="test.txt",
            chunk_index=i
        )
        for i in range(1000)
    ]

def test_embedding_throughput(large_chunk_set, benchmark):
    """Benchmark embedding throughput."""
    embedder = SentenceTransformerEmbedder(
        model_name="all-MiniLM-L6-v2",
        batch_size=32
    )
    
    def embed_all():
        return list(embedder.iter_embed(iter(large_chunk_set)))
    
    result = benchmark(embed_all)
    
    # Should process at least 100 chunks per second
    throughput = len(large_chunk_set) / benchmark.stats['mean']
    assert throughput > 100, f"Throughput too low: {throughput:.1f} chunks/sec"

@pytest.mark.asyncio
async def test_database_query_latency(db, embedder):
    """Test that vector search latency is acceptable."""
    # Setup: ingest 1000 chunks
    chunks = [
        DocumentChunk(
            content=f"Chunk {i}",
            source=f"doc_{i // 10}.txt",
            chunk_index=i % 10,
            embedding=[0.1] * 384
        )
        for i in range(1000)
    ]
    
    await db.write_chunks("perf_test", iter(chunks))
    
    # Measure query latency
    query_embedding = [0.1] * 384
    
    start = time.time()
    for _ in range(100):
        results = await db.vector_search("perf_test", query_embedding, top_k=10)
    elapsed = time.time() - start
    
    avg_latency = elapsed / 100
    # Queries should complete in under 100ms on average
    assert avg_latency < 0.1, f"Query latency too high: {avg_latency * 1000:.1f}ms"
```

### Memory Usage Testing

```python
# tests/performance/test_memory_usage.py
import tracemalloc
from src.splitter.recursive import RecursiveCharacterTextSplitter
from src.models import Document

def test_stream_processing_memory_efficiency():
    """Test that stream processing maintains low memory footprint."""
    # Create a very large document (10MB of text)
    large_text = "This is a test sentence. " * 400000
    document = Document(content=large_text, source="large.txt")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Start memory tracking
    tracemalloc.start()
    
    # Process chunks one at a time (streaming)
    chunk_count = 0
    for chunk in splitter.iter_chunks(document):
        chunk_count += 1
        # Simulate processing (e.g., embedding)
        _ = len(chunk.content)
    
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    # Peak memory should be much less than the full document size
    # (Allow 5MB for processing overhead)
    assert peak < 5 * 1024 * 1024, f"Memory usage too high: {peak / 1024 / 1024:.1f}MB"
    assert chunk_count > 1000, "Should have generated many chunks"
```

## 6. End-to-End Testing

E2E tests verify the complete system behavior with real data and realistic scenarios.

```python
# tests/e2e/test_rag_system.py
import pytest
from pathlib import Path
from src.ingest.ingest import run_ingestion
from src.retriever.vector import VectorRetriever

@pytest.mark.e2e
@pytest.mark.asyncio
async def test_complete_rag_workflow(tmp_path):
    """Test a complete RAG workflow from ingestion to retrieval."""
    # 1. Create test documents
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    
    (docs_dir / "doc1.txt").write_text(
        "Python is a high-level programming language known for its simplicity."
    )
    (docs_dir / "doc2.txt").write_text(
        "Machine learning is a subset of artificial intelligence."
    )
    
    # 2. Run ingestion
    collection_name = "e2e_test"
    await run_ingestion(
        source_dir=docs_dir,
        collection_name=collection_name,
        chunk_size=200,
        embedder_model="all-MiniLM-L6-v2"
    )
    
    # 3. Perform retrieval
    retriever = VectorRetriever(collection_name=collection_name)
    results = await retriever.retrieve("What is Python?")
    
    # 4. Verify results
    assert len(results) > 0
    assert any("Python" in r.content for r in results)
    # Top result should be relevant
    assert "Python" in results[0].content
```

## 7. Testing Best Practices

### Naming Conventions

```python
# Good test names describe what they test and the expected outcome
def test_embedder_returns_384_dimensional_vectors()
def test_splitter_handles_empty_documents_gracefully()
def test_database_connection_retries_on_failure()

# Bad test names are vague
def test_embedder()
def test_case_1()
def test_works()
```

### Test Organization

```
tests/
├── conftest.py              # Shared fixtures
├── unit/
│   ├── embedder/
│   │   ├── test_base.py
│   │   └── test_sentence_transformer.py
│   ├── splitter/
│   │   ├── test_recursive.py
│   │   └── test_semantic.py
│   └── database/
│       ├── test_base.py
│       └── test_sqlite.py
├── integration/
│   ├── test_ingestion_pipeline.py
│   └── test_retrieval_pipeline.py
├── performance/
│   ├── test_embedder_performance.py
│   └── test_memory_usage.py
└── e2e/
    └── test_rag_system.py
```

### Continuous Integration

Run different test suites at different stages:

```yaml
# .github/workflows/test.yml
- name: Unit Tests
  run: pytest tests/unit -v --cov

- name: Integration Tests
  run: pytest tests/integration -v

- name: Performance Tests (on main branch only)
  if: github.ref == 'refs/heads/main'
  run: pytest tests/performance -v --benchmark-only
```

### Mock External Services

For components that call external APIs, use mocks in tests:

```python
# tests/embedder/test_openai_embedder.py
from unittest.mock import Mock, patch
from src.embedder.openai import OpenAIEmbedder

@patch('httpx.AsyncClient.post')
def test_openai_embedder_api_call(mock_post):
    """Test OpenAI embedder without making real API calls."""
    # Setup mock response
    mock_response = Mock()
    mock_response.json.return_value = {
        "data": [{"embedding": [0.1, 0.2, 0.3]}]
    }
    mock_response.status_code = 200
    mock_post.return_value = mock_response
    
    # Test
    embedder = OpenAIEmbedder(api_key="test-key", model_name="text-embedding-ada-002")
    result = embedder.embed("test text")
    
    # Verify
    assert result == [0.1, 0.2, 0.3]
    mock_post.assert_called_once()
```

## 8. Test Coverage Goals

- **Unit tests**: 80%+ line coverage for core components
- **Integration tests**: Cover all major component interactions
- **Contract tests**: 100% of abstract interface methods
- **E2E tests**: At least one happy path and one error path
- **Performance tests**: Baseline metrics for critical operations

Use coverage reports to identify untested code:

```bash
pytest --cov=src --cov-report=html
open htmlcov/index.html
```

## 9. Testing the Abstractions

A key principle is testing the abstractions themselves to ensure they're well-designed:

```python
def test_all_embedders_satisfy_contract():
    """Verify all embedder implementations satisfy the contract."""
    from src.embedder.base import Embedder
    from src.embedder.sentence_transformer import SentenceTransformerEmbedder
    
    implementations = [
        SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2")
    ]
    
    for impl in implementations:
        assert isinstance(impl, Embedder)
        
        # Test required methods exist
        assert hasattr(impl, 'embed')
        assert hasattr(impl, 'iter_embed')
        
        # Test method signatures
        embedding = impl.embed("test")
        assert isinstance(embedding, list)
```

This comprehensive testing strategy ensures the framework is reliable, performant, and maintainable as it grows.


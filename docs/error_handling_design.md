# Error Handling and Resilience Design

This document outlines the error handling and resilience strategy for the modular RAG framework. Proper error handling is critical for production systems that need to be robust, maintainable, and debuggable.

## 1. Error Categories

The framework must handle three distinct categories of errors, each requiring a different response strategy:

### Transient Errors
Temporary failures that may succeed if retried:
-   Network timeouts when calling external APIs
-   Rate limiting from embedding or LLM services
-   Temporary database connection failures
-   Resource exhaustion (e.g., out of connections in pool)

**Strategy**: Retry with exponential backoff

### Permanent Errors
Failures that will not succeed even if retried:
-   Invalid data format or malformed documents
-   Missing files or inaccessible resources
-   Authentication failures (invalid API keys)
-   Configuration errors (wrong database URL)

**Strategy**: Fail fast, log clearly, and provide actionable error messages

### Partial Failures
Errors affecting a subset of a batch operation:
-   One document in a batch fails to parse
-   One chunk fails to embed due to content issues
-   One database write fails in a batch insert

**Strategy**: Log the failure, optionally collect failed items, and continue processing

## 2. Stream Processing Error Handling

Stream processing introduces unique error handling challenges because errors occur in the middle of a pipeline. Breaking the stream or raising exceptions can cause data loss and make debugging difficult.

### The Error-Tolerant Iterator Pattern

For operations that can have partial failures, use an error-tolerant iterator that logs failures but continues processing:

```python
from typing import Iterator, Callable, Optional
import logging

logger = logging.getLogger(__name__)

def error_tolerant_iterator(
    items: Iterator,
    transform: Callable,
    error_handler: Optional[Callable] = None
) -> Iterator:
    """
    Wraps an iterator to handle errors gracefully during transformation.
    
    Args:
        items: Iterator of items to process
        transform: Function to apply to each item
        error_handler: Optional function to call on errors (e.g., for dead letter queue)
    """
    for item in items:
        try:
            yield transform(item)
        except Exception as e:
            logger.error(f"Error processing item: {e}", exc_info=True)
            if error_handler:
                error_handler(item, e)
            # Continue processing remaining items
            continue
```

### Usage in TextSplitter

```python
class RecursiveTextSplitter(TextSplitter):
    def iter_chunks(self, document: Document) -> Iterator[DocumentChunk]:
        try:
            # Attempt to split the document
            chunks = self._split_text(document.content)
            for i, chunk_text in enumerate(chunks):
                yield DocumentChunk(
                    content=chunk_text,
                    source=document.source,
                    chunk_index=i,
                    metadata=document.metadata
                )
        except Exception as e:
            logger.error(
                f"Failed to split document from {document.source}: {e}",
                exc_info=True
            )
            # Yield the entire document as a single chunk as fallback
            yield DocumentChunk(
                content=document.content,
                source=document.source,
                chunk_index=0,
                metadata={**(document.metadata or {}), "split_error": str(e)}
            )
```

### Dead Letter Queue Pattern

For critical pipelines, failed items can be collected in a "dead letter queue" for later inspection and reprocessing:

```python
class DeadLetterQueue:
    """Collects items that failed processing for later review."""
    
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.failed_items = []
    
    def add(self, item: Any, error: Exception):
        self.failed_items.append({
            "item": item,
            "error": str(error),
            "timestamp": datetime.utcnow().isoformat()
        })
    
    def flush(self):
        if self.failed_items:
            with open(self.output_path, 'w') as f:
                json.dump(self.failed_items, f, indent=2)
            logger.info(f"Wrote {len(self.failed_items)} failed items to {self.output_path}")
```

## 3. Retry Strategies

For transient errors, implement intelligent retry logic with exponential backoff.

### Exponential Backoff Decorator

```python
import time
from functools import wraps
from typing import Type, Tuple

def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,)
):
    """
    Decorator that retries a function with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay between retries
        exceptions: Tuple of exception types to catch and retry
    """
    def decorator(func):
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries} failed: {e}. "
                            f"Retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(f"All {max_retries} retry attempts failed")
            raise last_exception
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries} failed: {e}. "
                            f"Retrying in {delay}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(f"All {max_retries} retry attempts failed")
            raise last_exception
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    return decorator
```

### Usage in API-Based Embedder

```python
import httpx

class OpenAIEmbedder(Embedder):
    @retry_with_backoff(
        max_retries=3,
        base_delay=1.0,
        exceptions=(httpx.TimeoutException, httpx.NetworkError)
    )
    def embed(self, text: str) -> List[float]:
        response = self.client.post(
            "https://api.openai.com/v1/embeddings",
            json={"input": text, "model": self.model_name},
            timeout=30.0
        )
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]
```

### Circuit Breaker Pattern

For persistent failures, use a circuit breaker to avoid overwhelming failing services:

```python
from enum import Enum
from datetime import datetime, timedelta

class CircuitState(Enum):
    CLOSED = "closed"  # Normal operation
    OPEN = "open"      # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
    
    def call(self, func, *args, **kwargs):
        if self.state == CircuitState.OPEN:
            if datetime.now() - self.last_failure_time > timedelta(seconds=self.timeout):
                self.state = CircuitState.HALF_OPEN
            else:
                raise Exception("Circuit breaker is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise e
    
    def _on_success(self):
        self.failure_count = 0
        self.state = CircuitState.CLOSED
    
    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.error(f"Circuit breaker opened after {self.failure_count} failures")
```

## 4. Database Resilience

Database operations require special error handling considerations due to connection management and transaction semantics.

### Connection Pool Management

```python
class PostgresDatabase(Database):
    async def connect(self):
        """Establish connection pool with retry logic."""
        for attempt in range(3):
            try:
                self.pool = await asyncpg.create_pool(
                    self.connection_string,
                    min_size=2,
                    max_size=10,
                    command_timeout=60,
                    timeout=30
                )
                logger.info("Database connection pool established")
                return
            except Exception as e:
                logger.error(f"Connection attempt {attempt + 1} failed: {e}")
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)
    
    async def disconnect(self):
        """Gracefully close connection pool."""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed")
```

### Transaction Handling for Batch Writes

```python
async def write_chunks(
    self, collection_name: str, chunks: Iterator[DocumentChunk]
) -> None:
    """Write chunks with transaction support and error recovery."""
    batch = []
    total_written = 0
    
    async with self.pool.acquire() as conn:
        for chunk in chunks:
            batch.append(chunk)
            
            if len(batch) >= self.batch_size:
                try:
                    async with conn.transaction():
                        # Batch insert within transaction
                        await self._insert_batch(conn, collection_name, batch)
                        total_written += len(batch)
                except Exception as e:
                    logger.error(f"Failed to write batch of {len(batch)} chunks: {e}")
                    # Optionally: Try to insert failed batch one-by-one
                    for single_chunk in batch:
                        try:
                            await self._insert_batch(conn, collection_name, [single_chunk])
                            total_written += 1
                        except Exception as inner_e:
                            logger.error(f"Failed to write single chunk: {inner_e}")
                
                batch = []
        
        # Write remaining chunks
        if batch:
            try:
                async with conn.transaction():
                    await self._insert_batch(conn, collection_name, batch)
                    total_written += len(batch)
            except Exception as e:
                logger.error(f"Failed to write final batch: {e}")
    
    logger.info(f"Wrote {total_written} chunks to {collection_name}")
```

### Vector Index Build Failures

```python
async def _ensure_collection_exists(self, conn, collection_name: str):
    """Create collection and handle index build failures."""
    try:
        # Create table
        await conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {collection_name} (
                id SERIAL PRIMARY KEY,
                content TEXT,
                source TEXT,
                embedding vector({self.embedding_dim})
            )
        """)
        
        # Create vector index (may be slow for large tables)
        await conn.execute(f"""
            CREATE INDEX IF NOT EXISTS {collection_name}_embedding_idx
            ON {collection_name}
            USING hnsw (embedding vector_cosine_ops)
        """)
        
    except asyncpg.exceptions.DuplicateTableError:
        # Table already exists, that's fine
        pass
    except Exception as e:
        logger.error(f"Failed to create index for {collection_name}: {e}")
        # Continue anyway - table is usable without index, just slower
```

## 5. Component-Specific Patterns

### TextSplitter: Handle Malformed Documents

```python
def iter_chunks(self, document: Document) -> Iterator[DocumentChunk]:
    if not document.content or not document.content.strip():
        logger.warning(f"Empty document from {document.source}")
        return
    
    try:
        chunks = self._split_text(document.content)
        for i, chunk_text in enumerate(chunks):
            if chunk_text.strip():  # Skip empty chunks
                yield DocumentChunk(
                    content=chunk_text,
                    source=document.source,
                    chunk_index=i,
                    metadata=document.metadata
                )
    except Exception as e:
        logger.error(f"Split failed for {document.source}: {e}")
        # Fallback: yield entire document as one chunk
        yield DocumentChunk(
            content=document.content[:self.max_chunk_size],
            source=document.source,
            chunk_index=0,
            metadata={**(document.metadata or {}), "split_error": str(e)}
        )
```

### Embedder: Handle Rate Limits and Timeouts

```python
class OpenAIEmbedder(Embedder):
    def __init__(self, api_key: str, model_name: str, batch_size: int = 16):
        self.batch_size = batch_size
        self.rate_limiter = AsyncLimiter(max_rate=60, time_period=60)  # 60 calls/minute
    
    @retry_with_backoff(max_retries=3, exceptions=(httpx.HTTPStatusError,))
    async def _embed_with_retry(self, texts: List[str]) -> List[List[float]]:
        async with self.rate_limiter:
            response = await self.client.post(
                "https://api.openai.com/v1/embeddings",
                json={"input": texts, "model": self.model_name},
                timeout=30.0
            )
            if response.status_code == 429:  # Rate limit
                retry_after = int(response.headers.get("Retry-After", "60"))
                await asyncio.sleep(retry_after)
                raise httpx.HTTPStatusError("Rate limited", request=..., response=response)
            response.raise_for_status()
            return [item["embedding"] for item in response.json()["data"]]
```

### Database: Handle Connection Failures

```python
async def vector_search(
    self, collection_name: str, query_embedding: List[float], top_k: int = 5
) -> List[SearchResult]:
    try:
        async with self.pool.acquire() as conn:
            results = await conn.fetch(f"""
                SELECT content, source, metadata,
                       1 - (embedding <=> $1) as similarity
                FROM {collection_name}
                ORDER BY embedding <=> $1
                LIMIT $2
            """, query_embedding, top_k)
            
            return [
                SearchResult(
                    content=r["content"],
                    source=r["source"],
                    similarity=r["similarity"],
                    metadata=r["metadata"]
                )
                for r in results
            ]
    except asyncpg.exceptions.UndefinedTableError:
        logger.error(f"Collection {collection_name} does not exist")
        return []
    except asyncpg.exceptions.ConnectionDoesNotExistError:
        logger.error("Database connection lost, attempting to reconnect")
        await self.connect()
        # Retry once after reconnection
        return await self.vector_search(collection_name, query_embedding, top_k)
```

### Retriever: Handle Empty Result Sets

```python
async def retrieve(self, query: str) -> List[SearchResult]:
    if not query or not query.strip():
        logger.warning("Empty query provided")
        return []
    
    try:
        query_embedding = self.embedder.embed(query)
        results = await self.db.vector_search(
            self.collection_name,
            query_embedding,
            top_k=self.top_k
        )
        
        if not results:
            logger.info(f"No results found for query: {query[:50]}...")
            return []
        
        return results
        
    except Exception as e:
        logger.error(f"Retrieval failed for query '{query[:50]}...': {e}", exc_info=True)
        return []  # Return empty results rather than raising
```

## 6. Best Practices Summary

1. **Log comprehensively**: Use structured logging with context (document source, chunk index, etc.)
2. **Fail gracefully**: Return empty results or default values rather than crashing the entire pipeline
3. **Use dead letter queues**: Collect failed items for later inspection in production systems
4. **Implement health checks**: Expose endpoints that verify database connectivity and service health
5. **Monitor error rates**: Track error rates and types to identify systemic issues
6. **Test error paths**: Write tests that deliberately trigger errors to verify handling logic
7. **Provide actionable errors**: Error messages should guide users toward resolution
8. **Use timeouts everywhere**: All I/O operations should have reasonable timeouts
9. **Implement graceful degradation**: The system should continue operating with reduced functionality when components fail
10. **Document failure modes**: Each component should document its failure modes and recovery strategies


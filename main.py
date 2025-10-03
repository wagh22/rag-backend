"""
Clean Vector-Only RAG Backend Service
No LLM dependencies - just vector storage and similarity search
"""

import logging
import os
import asyncio
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
import asyncpg
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import aiofiles
import json

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Database connection pool
db_pool = None

# Pydantic models for request/response
class UploadRequest(BaseModel):
    filename: str = Field(..., description="Name of the file")
    text: str = Field(..., description="Text content to process")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")

class UploadResponse(BaseModel):
    status: str = Field(..., description="Status of the upload")
    chunks_stored: int = Field(..., description="Number of chunks stored")
    message: Optional[str] = Field(None, description="Additional message")

class SearchRequest(BaseModel):
    query: str = Field(..., description="Text query to search for")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of results to return")
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Metadata filters")

class SearchResult(BaseModel):
    content: str = Field(..., description="Document content")
    metadata: Dict[str, Any] = Field(..., description="Document metadata")
    similarity: float = Field(..., description="Cosine similarity score")

class SearchResponse(BaseModel):
    results: List[SearchResult] = Field(..., description="Search results")
    query: str = Field(..., description="Original search query")
    total_results: int = Field(..., description="Number of results returned")

def simple_chunker(text: str, chunk_size: int = 500) -> List[str]:
    """Simple text chunking function."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_length = len(word)
        else:
            current_chunk.append(word)
            current_length += len(word) + 1
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

class EmbeddingService:
    """
    Local embedding service using TF-IDF with scikit-learn.
    Works completely offline with no internet connection required.
    """
    
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=1000,  # Limit vocabulary size
            stop_words='english',  # Remove common English stop words
            ngram_range=(1, 3),  # Use unigrams, bigrams, and trigrams
            lowercase=True,
            strip_accents='ascii',
            min_df=1,  # Include terms that appear in at least 1 document
            max_df=0.95,  # Exclude terms that appear in more than 95% of documents
            token_pattern=r'\b[a-zA-Z]{2,}\b'  # Only words with 2+ letters
        )
        
        # Track if vectorizer is fitted
        self.is_fitted = False
        self.dimension = 1000  # Initial max dimension, will be updated after fitting
        self.document_cache = []  # Store documents for fitting
        
        logger.info(f"Initialized local TF-IDF embedding service with dimension {self.dimension}")
    
    
    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate TF-IDF embedding for text.
        Works completely offline using scikit-learn.
        """
        import numpy as np
        
        # Add text to cache for fitting
        if text not in self.document_cache:
            self.document_cache.append(text)
        
        # If not fitted yet, fit with all cached documents
        if not self.is_fitted and len(self.document_cache) >= 1:
            # Create a more diverse corpus for better vocabulary
            corpus = self.document_cache.copy()
            
            # Add some common words to ensure we get more features
            corpus.extend([
                "document text content information data",
                "system application service process method",
                "user account password security authentication",
                "company policy procedure guideline requirement",
                "employee work business professional organization"
            ])
            
            self.vectorizer.fit(corpus)
            self.is_fitted = True
            actual_features = len(self.vectorizer.vocabulary_)
            self.dimension = min(actual_features, 1000)  # Update actual dimension
            logger.info(f"TF-IDF vectorizer fitted with {len(corpus)} documents, {actual_features} features, dimension: {self.dimension}")
        
        # Generate TF-IDF vector
        tfidf_vector = self.vectorizer.transform([text])
        
        # Convert sparse matrix to dense array
        dense_vector = tfidf_vector.toarray()[0]
        
        # Use actual vector dimensions (no padding needed)
        # The vector dimension is determined by the vocabulary size
        
        # Normalize the vector (L2 normalization)
        norm = np.linalg.norm(dense_vector)
        if norm > 0:
            dense_vector = dense_vector / norm
        
        return dense_vector.tolist()
    
    def get_vocabulary_size(self) -> int:
        """Get the current vocabulary size."""
        if self.is_fitted:
            return len(self.vectorizer.vocabulary_)
        return 0

# Global embedding service instance
embedding_service = EmbeddingService()

async def init_database():
    """Initialize database connection and create tables."""
    global db_pool
    
    try:
        # Database connection parameters
        db_config = {
            'host': os.getenv('DB_HOST', 'localhost'),
            'port': int(os.getenv('DB_PORT', '5432')),
            'database': os.getenv('DB_NAME', 'rag'),
            'user': os.getenv('DB_USER', 'postgres'),
            'password': os.getenv('DB_PASSWORD', 'postgres')
        }
        
        logger.info(f"Connecting to database: {db_config['host']}:{db_config['port']}/{db_config['database']}")
        
        # Create connection pool
        db_pool = await asyncpg.create_pool(**db_config, min_size=2, max_size=10)
        
        # Create tables
        async with db_pool.acquire() as conn:
            # Enable vector extension
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Create documents table with dynamic vector dimension
            vector_dimension = embedding_service.dimension
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB DEFAULT '{{}}',
                    embedding VECTOR({vector_dimension}),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Create indexes
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS documents_filename_idx ON documents (filename);
            """)
            
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS documents_metadata_idx ON documents USING GIN (metadata);
            """)
            
            # Create vector similarity index
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS documents_embedding_idx ON documents 
                USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
            """)
            
        logger.info("Database initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise

async def close_database():
    """Close database connections."""
    global db_pool
    if db_pool:
        await db_pool.close()
        logger.info("Database connections closed")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan events."""
    # Startup
    logger.info("Starting Vector RAG backend service...")
    try:
        await init_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Vector RAG backend service...")
    try:
        await close_database()
        logger.info("Database connections closed")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

# Create FastAPI application
app = FastAPI(
    title="Vector RAG Backend Service",
    description="A pure vector-based RAG backend service with PostgreSQL and pgvector",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint with service information."""
    return {
        "service": "Vector RAG Backend Service",
        "version": "1.0.0",
        "status": "running",
        "description": "Production-ready vector storage and similarity search service",
        "embedding_service": "Local TF-IDF (offline)",
        "endpoints": {
            "upload": "/upload",
            "upload_file": "/upload-file", 
            "search": "/search",
            "health": "/health",
            "stats": "/stats",
            "embedding_status": "/embedding/status",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        async with db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
            
            # Get document count
            doc_count = await conn.fetchval("SELECT COUNT(*) FROM documents")
            
        return {
            "status": "healthy",
            "database": "connected",
            "total_documents": doc_count
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e)
        }

@app.post("/upload", response_model=UploadResponse)
async def upload_document(request: UploadRequest):
    """
    Upload and process a document.
    
    Accepts raw text, splits it into chunks, generates mock embeddings,
    and stores everything in PostgreSQL.
    """
    try:
        # Simple text chunking
        chunks = simple_chunker(request.text)
        stored_count = 0
        
        async with db_pool.acquire() as conn:
            for i, chunk in enumerate(chunks):
                try:
                    # Generate embedding using the embedding service
                    embedding = await embedding_service.generate_embedding(chunk)
                    
                    # Prepare metadata
                    chunk_metadata = {
                        **request.metadata, 
                        "chunk_index": i, 
                        "total_chunks": len(chunks)
                    }
                    
                    # Convert vector to string format for PostgreSQL
                    embedding_str = '[' + ','.join(map(str, embedding)) + ']'
                    
                    # Store chunk in database
                    await conn.execute("""
                        INSERT INTO documents (filename, content, metadata, embedding)
                        VALUES ($1, $2, $3, $4::vector)
                    """, request.filename, chunk, json.dumps(chunk_metadata), embedding_str)
                    
                    stored_count += 1
                    
                except HTTPException:
                    # Re-raise HTTPExceptions (like embedding service not configured)
                    raise
                except Exception as e:
                    logger.error(f"Failed to store chunk {i}: {e}")
                    continue
        
        return UploadResponse(
            status="success",
            chunks_stored=stored_count,
            message=f"Successfully processed {stored_count} chunks"
        )
        
    except HTTPException:
        # Re-raise HTTPExceptions (like embedding service not configured)
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/upload-file")
async def upload_file(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(default="{}")
):
    """
    Upload a file directly.
    
    Supports text files.
    """
    try:
        # Parse metadata
        try:
            metadata_dict = json.loads(metadata) if metadata else {}
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid metadata JSON")
        
        # Read file content
        content = await file.read()
        
        # Decode content
        try:
            text_content = content.decode('utf-8')
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="File must be UTF-8 encoded text")
        
        # Save file to data directory
        data_dir = "./data"
        os.makedirs(data_dir, exist_ok=True)
        file_path = os.path.join(data_dir, file.filename)
        
        async with aiofiles.open(file_path, 'w', encoding='utf-8') as f:
            await f.write(text_content)
        
        # Process using the upload endpoint logic
        upload_request = UploadRequest(
            filename=file.filename,
            text=text_content,
            metadata=metadata_dict
        )
        
        return await upload_document(upload_request)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")

@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """
    Search for similar documents using text queries.
    
    Accepts a text query, generates a vector, and performs similarity search.
    """
    try:
        # Generate vector from text query using embedding service
        query_vector = await embedding_service.generate_embedding(request.query)
        
        async with db_pool.acquire() as conn:
            # Build the query
            query_sql = """
                SELECT content, metadata, embedding <=> $1::vector as distance
                FROM documents
            """
            # Convert vector to string format for PostgreSQL
            vector_str = '[' + ','.join(map(str, query_vector)) + ']'
            params = [vector_str]
            
            # Add metadata filters
            if request.filters:
                filter_conditions = []
                param_index = 2
                for key, value in request.filters.items():
                    filter_conditions.append(f"metadata->>'{key}' = ${param_index}")
                    params.append(str(value))
                    param_index += 1
                
                if filter_conditions:
                    query_sql += " WHERE " + " AND ".join(filter_conditions)
            
            query_sql += f" ORDER BY distance LIMIT {request.top_k}"
            
            # Execute search
            results = await conn.fetch(query_sql, *params)
            
            # Convert results
            search_results = []
            for row in results:
                similarity = 1.0 - row['distance']  # Convert distance to similarity
                search_results.append(SearchResult(
                    content=row['content'],
                    metadata=json.loads(row['metadata']) if isinstance(row['metadata'], str) else row['metadata'],
                    similarity=similarity
                ))
            
            return SearchResponse(
                results=search_results,
                query=request.query,
                total_results=len(search_results)
            )
        
    except HTTPException:
        # Re-raise HTTPExceptions (like embedding service not configured)
        raise
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete all chunks for a specific filename."""
    try:
        async with db_pool.acquire() as conn:
            result = await conn.execute("DELETE FROM documents WHERE filename = $1", filename)
            deleted_count = int(result.split()[-1])
            
            return {
                "status": "success",
                "filename": filename,
                "deleted_chunks": deleted_count
            }
        
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=f"Delete failed: {str(e)}")

@app.get("/stats")
async def get_document_stats():
    """Get statistics about stored documents."""
    try:
        async with db_pool.acquire() as conn:
            total_chunks = await conn.fetchval("SELECT COUNT(*) FROM documents")
            
            filenames = await conn.fetch("SELECT DISTINCT filename FROM documents")
            unique_files = [row['filename'] for row in filenames]
            
            return {
                "total_chunks": total_chunks,
                "unique_files": len(unique_files),
                "files": unique_files,
                "embedding_dimension": embedding_service.dimension,
                "status": "success"
            }
        
    except Exception as e:
        logger.error(f"Stats retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")

@app.get("/embedding/status")
async def get_embedding_status():
    """Get embedding service configuration status."""
    return {
        "service": "Local TF-IDF Embedding Service",
        "status": "configured" if embedding_service.is_fitted else "ready",
        "type": "offline",
        "dimension": embedding_service.dimension,
        "vocabulary_size": embedding_service.get_vocabulary_size(),
        "documents_processed": len(embedding_service.document_cache),
        "message": "Local TF-IDF embeddings using scikit-learn - no internet required",
        "features": [
            "Completely offline",
            "No external API calls",
            "TF-IDF with n-grams",
            "English stop words removal",
            "L2 normalized vectors"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    
    # Get configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,  # Set to False in production
        log_level=os.getenv("LOG_LEVEL", "info").lower()
    )

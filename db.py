"""
Database connection and schema management for RAG backend.
"""

import asyncio
import logging
from typing import List, Dict, Any, Optional, Tuple
import asyncpg
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None
        self.db_url = os.getenv("DATABASE_URL")
        self.embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
        
    async def initialize_pool(self) -> None:
        """Initialize the connection pool."""
        try:
            self.pool = await asyncpg.create_pool(
                self.db_url,
                min_size=5,
                max_size=20,
                command_timeout=60
            )
            logger.info("Database connection pool initialized")
        except Exception as e:
            logger.error(f"Failed to initialize database pool: {e}")
            raise
    
    async def close_pool(self) -> None:
        """Close the connection pool."""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed")
    
    async def create_tables(self) -> None:
        """Create the documents table and necessary extensions."""
        if not self.pool:
            raise RuntimeError("Database pool not initialized")
            
        async with self.pool.acquire() as conn:
            try:
                # Enable pgvector extension
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                
                # Create documents table
                create_table_query = f"""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    filename TEXT NOT NULL,
                    metadata JSONB DEFAULT '{{}}',
                    content TEXT NOT NULL,
                    embedding VECTOR({self.embedding_dimension}),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
                await conn.execute(create_table_query)
                
                # Create index for efficient similarity search
                index_query = """
                CREATE INDEX IF NOT EXISTS documents_embedding_idx 
                ON documents USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
                """
                await conn.execute(index_query)
                
                # Create index on filename for faster lookups
                await conn.execute("""
                    CREATE INDEX IF NOT EXISTS documents_filename_idx 
                    ON documents (filename);
                """)
                
                # Create index on metadata for filtering
                await conn.execute("""
                    CREATE INDEX IF NOT EXISTS documents_metadata_idx 
                    ON documents USING GIN (metadata);
                """)
                
                logger.info("Database tables and indexes created successfully")
                
            except Exception as e:
                logger.error(f"Failed to create tables: {e}")
                raise
    
    async def insert_document_chunk(
        self, 
        filename: str, 
        content: str, 
        embedding: List[float], 
        metadata: Dict[str, Any] = None
    ) -> int:
        """Insert a document chunk with its embedding."""
        if not self.pool:
            raise RuntimeError("Database pool not initialized")
            
        if metadata is None:
            metadata = {}
            
        async with self.pool.acquire() as conn:
            try:
                query = """
                INSERT INTO documents (filename, content, embedding, metadata)
                VALUES ($1, $2, $3, $4)
                RETURNING id;
                """
                result = await conn.fetchval(
                    query, filename, content, embedding, metadata
                )
                return result
            except Exception as e:
                logger.error(f"Failed to insert document chunk: {e}")
                raise
    
    async def insert_document_chunks_batch(
        self, 
        chunks: List[Tuple[str, str, List[float], Dict[str, Any]]]
    ) -> List[int]:
        """Insert multiple document chunks in a batch."""
        if not self.pool:
            raise RuntimeError("Database pool not initialized")
            
        async with self.pool.acquire() as conn:
            try:
                query = """
                INSERT INTO documents (filename, content, embedding, metadata)
                VALUES ($1, $2, $3, $4)
                RETURNING id;
                """
                
                ids = []
                async with conn.transaction():
                    for filename, content, embedding, metadata in chunks:
                        if metadata is None:
                            metadata = {}
                        result = await conn.fetchval(
                            query, filename, content, embedding, metadata
                        )
                        ids.append(result)
                
                return ids
            except Exception as e:
                logger.error(f"Failed to insert document chunks batch: {e}")
                raise
    
    async def similarity_search(
        self, 
        query_embedding: List[float], 
        top_k: int = 5,
        metadata_filter: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """Perform similarity search using cosine distance."""
        if not self.pool:
            raise RuntimeError("Database pool not initialized")
            
        async with self.pool.acquire() as conn:
            try:
                # Build the query with optional metadata filtering
                base_query = """
                SELECT 
                    id,
                    filename,
                    content,
                    metadata,
                    1 - (embedding <=> $1) as similarity_score
                FROM documents
                """
                
                params = [query_embedding]
                where_conditions = []
                
                if metadata_filter:
                    for key, value in metadata_filter.items():
                        where_conditions.append(f"metadata ->> ${len(params) + 1} = ${len(params) + 2}")
                        params.extend([key, str(value)])
                
                if where_conditions:
                    base_query += " WHERE " + " AND ".join(where_conditions)
                
                base_query += f" ORDER BY embedding <=> $1 LIMIT {top_k};"
                
                rows = await conn.fetch(base_query, *params)
                
                results = []
                for row in rows:
                    results.append({
                        "id": row["id"],
                        "filename": row["filename"],
                        "content": row["content"],
                        "metadata": row["metadata"],
                        "score": float(row["similarity_score"])
                    })
                
                return results
                
            except Exception as e:
                logger.error(f"Failed to perform similarity search: {e}")
                raise
    
    async def get_document_count(self) -> int:
        """Get the total number of document chunks."""
        if not self.pool:
            raise RuntimeError("Database pool not initialized")
            
        async with self.pool.acquire() as conn:
            try:
                result = await conn.fetchval("SELECT COUNT(*) FROM documents;")
                return result
            except Exception as e:
                logger.error(f"Failed to get document count: {e}")
                raise
    
    async def delete_documents_by_filename(self, filename: str) -> int:
        """Delete all document chunks for a given filename."""
        if not self.pool:
            raise RuntimeError("Database pool not initialized")
            
        async with self.pool.acquire() as conn:
            try:
                result = await conn.execute(
                    "DELETE FROM documents WHERE filename = $1;", filename
                )
                # Extract number of deleted rows from result string
                deleted_count = int(result.split()[-1])
                return deleted_count
            except Exception as e:
                logger.error(f"Failed to delete documents: {e}")
                raise

# Global database manager instance
db_manager = DatabaseManager()

async def get_db_manager() -> DatabaseManager:
    """Get the database manager instance."""
    return db_manager

async def init_database():
    """Initialize database connection and create tables."""
    await db_manager.initialize_pool()
    await db_manager.create_tables()

async def close_database():
    """Close database connections."""
    await db_manager.close_pool()

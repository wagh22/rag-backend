"""
FastAPI routes for RAG backend service.
"""

import logging
import os
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
import aiofiles

from db import get_db_manager
from embedding import get_embedding_manager

logger = logging.getLogger(__name__)

# Pydantic models for request/response
class UploadRequest(BaseModel):
    filename: str = Field(..., description="Name of the file")
    text: str = Field(..., description="Text content to process")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")

class UploadResponse(BaseModel):
    status: str = Field(..., description="Status of the upload")
    chunks_stored: int = Field(..., description="Number of chunks stored")
    message: Optional[str] = Field(None, description="Additional message")

class EmbedRequest(BaseModel):
    text: str = Field(..., description="Text to generate embedding for")

class EmbedResponse(BaseModel):
    embedding: List[float] = Field(..., description="Generated embedding vector")
    model: str = Field(..., description="Model used for embedding")

class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query text")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of results to return")
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Metadata filters")

class SearchResult(BaseModel):
    content: str = Field(..., description="Document content")
    metadata: Dict[str, Any] = Field(..., description="Document metadata")
    score: float = Field(..., description="Similarity score")

class SearchResponse(BaseModel):
    results: List[SearchResult] = Field(..., description="Search results")
    query: str = Field(..., description="Original query")
    total_results: int = Field(..., description="Number of results returned")

# Create router
router = APIRouter()

@router.post("/upload", response_model=UploadResponse)
async def upload_document(request: UploadRequest):
    """
    Upload and process a document.
    
    Accepts raw text, splits it into chunks, generates embeddings,
    and stores everything in the database.
    """
    try:
        db_manager = await get_db_manager()
        embedding_manager = get_embedding_manager()
        
        # Determine if content is CSV based on filename or content
        is_csv = (
            request.filename.lower().endswith('.csv') or
            ',' in request.text[:1000]  # Simple heuristic
        )
        
        # Process the upload
        processed_chunks = await embedding_manager.process_file_upload(
            filename=request.filename,
            content=request.text,
            metadata=request.metadata,
            is_csv=is_csv
        )
        
        # Store chunks in database
        chunk_data = [
            (chunk["filename"], chunk["content"], chunk["embedding"], chunk["metadata"])
            for chunk in processed_chunks
        ]
        
        chunk_ids = await db_manager.insert_document_chunks_batch(chunk_data)
        
        logger.info(f"Successfully stored {len(chunk_ids)} chunks for file: {request.filename}")
        
        return UploadResponse(
            status="success",
            chunks_stored=len(chunk_ids),
            message=f"Successfully processed and stored {len(chunk_ids)} chunks"
        )
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@router.post("/upload-file")
async def upload_file(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(default="{}")
):
    """
    Upload a file directly.
    
    Supports text files and CSV files.
    """
    try:
        import json
        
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

@router.post("/embed", response_model=EmbedResponse)
async def generate_embedding(request: EmbedRequest):
    """
    Generate embedding for given text.
    
    Returns the embedding vector without storing it.
    """
    try:
        embedding_manager = get_embedding_manager()
        
        embedding = await embedding_manager.generate_embedding(request.text)
        
        return EmbedResponse(
            embedding=embedding,
            model=embedding_manager.model
        )
        
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

@router.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """
    Search for similar documents.
    
    Embeds the query text and performs vector similarity search.
    """
    try:
        db_manager = await get_db_manager()
        embedding_manager = get_embedding_manager()
        
        # Generate embedding for query
        query_embedding = await embedding_manager.generate_embedding(request.query)
        
        # Perform similarity search
        results = await db_manager.similarity_search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            metadata_filter=request.filters if request.filters else None
        )
        
        # Format results
        search_results = [
            SearchResult(
                content=result["content"],
                metadata=result["metadata"],
                score=result["score"]
            )
            for result in results
        ]
        
        return SearchResponse(
            results=search_results,
            query=request.query,
            total_results=len(search_results)
        )
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@router.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        db_manager = await get_db_manager()
        doc_count = await db_manager.get_document_count()
        
        return {
            "status": "healthy",
            "database": "connected",
            "total_documents": doc_count
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e)
        }

@router.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete all chunks for a specific filename."""
    try:
        db_manager = await get_db_manager()
        deleted_count = await db_manager.delete_documents_by_filename(filename)
        
        return {
            "status": "success",
            "filename": filename,
            "deleted_chunks": deleted_count
        }
        
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=f"Delete failed: {str(e)}")

@router.get("/documents/stats")
async def get_document_stats():
    """Get statistics about stored documents."""
    try:
        db_manager = await get_db_manager()
        
        # This would require additional queries to get detailed stats
        # For now, just return basic count
        total_count = await db_manager.get_document_count()
        
        return {
            "total_chunks": total_count,
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"Stats retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")

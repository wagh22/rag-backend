"""
Embedding generation utilities for RAG backend.
"""

import logging
import os
import re
from typing import List, Dict, Any
import tiktoken
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class EmbeddingManager:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
        self.encoding = tiktoken.get_encoding("cl100k_base")  # Used by text-embedding models
        
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text."""
        return len(self.encoding.encode(text))
    
    def split_text_into_chunks(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks."""
        if metadata is None:
            metadata = {}
            
        # Clean the text
        text = self._clean_text(text)
        
        # If text is short enough, return as single chunk
        if self.count_tokens(text) <= self.chunk_size:
            return [{
                "content": text,
                "metadata": {**metadata, "chunk_index": 0, "total_chunks": 1}
            }]
        
        # Split into sentences first for better chunk boundaries
        sentences = self._split_into_sentences(text)
        
        chunks = []
        current_chunk = ""
        current_tokens = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # If adding this sentence would exceed chunk size, finalize current chunk
            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                chunks.append({
                    "content": current_chunk.strip(),
                    "metadata": {**metadata, "chunk_index": chunk_index}
                })
                
                # Start new chunk with overlap from previous chunk
                overlap_text = self._get_overlap_text(current_chunk, self.chunk_overlap)
                current_chunk = overlap_text + " " + sentence
                current_tokens = self.count_tokens(current_chunk)
                chunk_index += 1
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
                current_tokens += sentence_tokens
        
        # Add the last chunk if it has content
        if current_chunk.strip():
            chunks.append({
                "content": current_chunk.strip(),
                "metadata": {**metadata, "chunk_index": chunk_index}
            })
        
        # Update total_chunks in metadata
        total_chunks = len(chunks)
        for chunk in chunks:
            chunk["metadata"]["total_chunks"] = total_chunks
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters that might cause issues
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        return text.strip()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using simple regex."""
        # Split on sentence endings, but keep the punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """Get the last N tokens worth of text for overlap."""
        words = text.split()
        if len(words) <= overlap_tokens // 2:  # Rough estimate: 2 words per token
            return text
        
        # Take the last portion of words for overlap
        overlap_words = words[-(overlap_tokens // 2):]
        return " ".join(overlap_words)
    
    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = await self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts in batch."""
        try:
            # OpenAI API has limits on batch size, so we'll process in smaller batches
            batch_size = 100
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                response = await self.client.embeddings.create(
                    model=self.model,
                    input=batch_texts
                )
                batch_embeddings = [data.embedding for data in response.data]
                all_embeddings.extend(batch_embeddings)
            
            return all_embeddings
        except Exception as e:
            logger.error(f"Failed to generate embeddings batch: {e}")
            raise
    
    def parse_csv_content(self, csv_content: str, filename: str) -> List[Dict[str, Any]]:
        """Parse CSV content and return list of documents."""
        try:
            import pandas as pd
            from io import StringIO
            
            # Read CSV from string
            df = pd.read_csv(StringIO(csv_content))
            
            documents = []
            for index, row in df.iterrows():
                # Convert row to text representation
                content_parts = []
                metadata = {"source_file": filename, "row_index": index}
                
                for column, value in row.items():
                    if pd.notna(value):
                        content_parts.append(f"{column}: {value}")
                        # Also store individual fields in metadata
                        metadata[column] = str(value)
                
                content = " | ".join(content_parts)
                documents.append({
                    "content": content,
                    "metadata": metadata
                })
            
            return documents
        except Exception as e:
            logger.error(f"Failed to parse CSV content: {e}")
            raise
    
    async def process_file_upload(
        self, 
        filename: str, 
        content: str, 
        metadata: Dict[str, Any] = None,
        is_csv: bool = False
    ) -> List[Dict[str, Any]]:
        """Process uploaded file content and return chunks with embeddings."""
        if metadata is None:
            metadata = {}
        
        try:
            # Parse CSV if needed
            if is_csv:
                documents = self.parse_csv_content(content, filename)
                all_chunks = []
                for doc in documents:
                    doc_metadata = {**metadata, **doc["metadata"]}
                    chunks = self.split_text_into_chunks(doc["content"], doc_metadata)
                    all_chunks.extend(chunks)
            else:
                # Regular text processing
                base_metadata = {**metadata, "source_file": filename}
                all_chunks = self.split_text_into_chunks(content, base_metadata)
            
            # Generate embeddings for all chunks
            chunk_texts = [chunk["content"] for chunk in all_chunks]
            embeddings = await self.generate_embeddings_batch(chunk_texts)
            
            # Combine chunks with embeddings
            processed_chunks = []
            for chunk, embedding in zip(all_chunks, embeddings):
                processed_chunks.append({
                    "filename": filename,
                    "content": chunk["content"],
                    "embedding": embedding,
                    "metadata": chunk["metadata"]
                })
            
            return processed_chunks
            
        except Exception as e:
            logger.error(f"Failed to process file upload: {e}")
            raise

# Global embedding manager instance
embedding_manager = EmbeddingManager()

def get_embedding_manager() -> EmbeddingManager:
    """Get the embedding manager instance."""
    return embedding_manager

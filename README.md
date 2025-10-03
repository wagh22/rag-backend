# RAG Backend Service

A Retrieval Augmented Generation (RAG) backend service built with FastAPI and PostgreSQL with pgvector for efficient vector similarity search.

## Features

- **Document Upload**: Process text files and CSV files with automatic chunking
- **Vector Embeddings**: Generate embeddings using OpenAI's embedding models
- **Similarity Search**: Fast vector similarity search with metadata filtering
- **Batch Processing**: Efficient batch processing for multiple documents
- **RESTful API**: Clean REST API with automatic documentation
- **Database Integration**: PostgreSQL with pgvector extension for vector operations

## Architecture

```
├── main.py           # FastAPI application entrypoint
├── routes.py         # API route definitions
├── db.py            # Database connection and operations
├── embedding.py     # Embedding generation utilities
├── requirements.txt # Python dependencies
├── .env            # Environment configuration
└── data/           # Local file storage directory
```

## Prerequisites

- Python 3.8+
- Docker (for PostgreSQL with pgvector)
- OpenAI API key

## Quick Start

### 1. Start PostgreSQL with pgvector

```bash
docker run -d \
  --name rag-postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=rag \
  -p 5432:5432 \
  ankane/pgvector
```

### 2. Clone and Setup

```bash
# Clone the repository (or create the directory)
mkdir rag-backend && cd rag-backend

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment

Copy `.env.example` to `.env` and update the configuration:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```env
# Database Configuration
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag
DB_HOST=localhost
DB_PORT=5432
DB_NAME=rag
DB_USER=postgres
DB_PASSWORD=postgres

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Application Configuration
CHUNK_SIZE=500
CHUNK_OVERLAP=50
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536

# Logging
LOG_LEVEL=INFO
```

### 4. Run the Service

```bash
python main.py
```

The service will start on `http://localhost:8000`

## API Documentation

Once the service is running, visit:
- **Interactive API Docs**: http://localhost:8000/docs
- **ReDoc Documentation**: http://localhost:8000/redoc

## API Endpoints

### POST /api/v1/upload

Upload and process text content.

**Request:**
```json
{
  "filename": "loan_policy.txt",
  "text": "Loan repayment must be done within 12 months...",
  "metadata": { "type": "policy", "department": "finance" }
}
```

**Response:**
```json
{
  "status": "success",
  "chunks_stored": 3,
  "message": "Successfully processed and stored 3 chunks"
}
```

### POST /api/v1/upload-file

Upload a file directly.

**Request:**
```bash
curl -X POST "http://localhost:8000/api/v1/upload-file" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.txt" \
  -F 'metadata={"type": "document", "category": "legal"}'
```

### POST /api/v1/embed

Generate embedding for text.

**Request:**
```json
{
  "text": "What is the loan repayment period?"
}
```

**Response:**
```json
{
  "embedding": [0.1, -0.2, 0.3, ...],
  "model": "text-embedding-3-small"
}
```

### POST /api/v1/search

Search for similar documents.

**Request:**
```json
{
  "query": "What is the loan repayment period?",
  "top_k": 5,
  "filters": { "type": "policy" }
}
```

**Response:**
```json
{
  "results": [
    {
      "content": "Loan repayment must be done within 12 months...",
      "metadata": { "type": "policy", "department": "finance" },
      "score": 0.89
    }
  ],
  "query": "What is the loan repayment period?",
  "total_results": 1
}
```

### GET /api/v1/health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "database": "connected",
  "total_documents": 150
}
```

### DELETE /api/v1/documents/{filename}

Delete all chunks for a specific filename.

**Response:**
```json
{
  "status": "success",
  "filename": "document.txt",
  "deleted_chunks": 5
}
```

## Usage Examples

### Upload a Text Document

```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/upload",
    json={
        "filename": "company_policy.txt",
        "text": "Our company policy states that all employees must...",
        "metadata": {"type": "policy", "department": "HR"}
    }
)
print(response.json())
```

### Upload a CSV File

```python
import requests

csv_content = """name,age,department
John Doe,30,Engineering
Jane Smith,25,Marketing
Bob Johnson,35,Sales"""

response = requests.post(
    "http://localhost:8000/api/v1/upload",
    json={
        "filename": "employees.csv",
        "text": csv_content,
        "metadata": {"type": "employee_data", "source": "HR_system"}
    }
)
print(response.json())
```

### Search Documents

```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/search",
    json={
        "query": "employee benefits policy",
        "top_k": 3,
        "filters": {"type": "policy"}
    }
)

for result in response.json()["results"]:
    print(f"Score: {result['score']:.3f}")
    print(f"Content: {result['content'][:100]}...")
    print(f"Metadata: {result['metadata']}")
    print("---")
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql://postgres:postgres@localhost:5432/rag` |
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `CHUNK_SIZE` | Maximum tokens per chunk | `500` |
| `CHUNK_OVERLAP` | Token overlap between chunks | `50` |
| `EMBEDDING_MODEL` | OpenAI embedding model | `text-embedding-3-small` |
| `EMBEDDING_DIMENSION` | Embedding vector dimension | `1536` |
| `LOG_LEVEL` | Logging level | `INFO` |

### Supported File Types

- **Text files**: `.txt`, `.md`, etc.
- **CSV files**: Automatically parsed into individual documents
- **Raw text**: Direct text input via API

## Database Schema

The service creates a `documents` table with the following structure:

```sql
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    content TEXT NOT NULL,
    embedding VECTOR(1536),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for efficient search
CREATE INDEX documents_embedding_idx ON documents 
USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE INDEX documents_filename_idx ON documents (filename);
CREATE INDEX documents_metadata_idx ON documents USING GIN (metadata);
```

## Development

### Running in Development Mode

```bash
# Install development dependencies
pip install -r requirements.txt

# Run with auto-reload
python main.py
```

### Database Management

```bash
# Connect to PostgreSQL
docker exec -it rag-postgres psql -U postgres -d rag

# View documents
SELECT id, filename, metadata, LEFT(content, 100) as content_preview 
FROM documents LIMIT 5;

# Check vector extension
SELECT * FROM pg_extension WHERE extname = 'vector';
```

### Testing the Service

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Upload test document
curl -X POST "http://localhost:8000/api/v1/upload" \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "test.txt",
    "text": "This is a test document for the RAG system.",
    "metadata": {"type": "test"}
  }'

# Search test
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "test document",
    "top_k": 3
  }'
```

## Production Deployment

### Docker Deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "main.py"]
```

### Environment Configuration

For production, ensure:

1. Set strong database passwords
2. Configure CORS properly
3. Use environment-specific `.env` files
4. Enable proper logging
5. Set up monitoring and health checks

### Scaling Considerations

- Use connection pooling (already implemented)
- Consider read replicas for search-heavy workloads
- Implement caching for frequently accessed embeddings
- Use load balancers for multiple service instances

## Troubleshooting

### Common Issues

1. **Database Connection Failed**
   - Ensure PostgreSQL is running
   - Check connection parameters in `.env`
   - Verify pgvector extension is installed

2. **OpenAI API Errors**
   - Verify API key is correct
   - Check API quota and rate limits
   - Ensure internet connectivity

3. **Memory Issues**
   - Reduce `CHUNK_SIZE` for large documents
   - Process files in smaller batches
   - Monitor memory usage during uploads

### Logs

Check application logs for detailed error information:

```bash
# View recent logs
tail -f app.log

# Search for errors
grep ERROR app.log
```

## License

This project is licensed under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For issues and questions:
- Check the [API documentation](http://localhost:8000/docs)
- Review the logs for error details
- Open an issue in the repository

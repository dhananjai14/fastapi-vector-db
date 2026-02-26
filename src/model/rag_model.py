from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata for a document"""
    filename: str
    content_type: Optional[str] = None
    file_size: Optional[int] = None
    doc_id: Optional[str] = None
    processed_at: Optional[str] = None
    total_chunks: Optional[int] = None
    chunk_index: Optional[int] = None
    custom_metadata: Optional[Dict[str, Any]] = None


class ChunkData(BaseModel):
    """Represents a single text chunk"""
    chunk_id: str
    text: str
    embedding: Optional[List[float]] = None
    metadata: DocumentMetadata
    
    class Config:
        arbitrary_types_allowed = True


class Document(BaseModel):
    """Represents a complete document"""
    doc_id: str
    filename: str
    content: str
    metadata: DocumentMetadata
    chunks: List[ChunkData] = []


class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    async_processing: bool = Field(
        default=False,
        description="Process document in background"
    )


class IngestResponse(BaseModel):
    """Response model for document ingestion"""
    doc_id: str
    filename: str
    chunks_created: int
    status: str = "success"
    message: Optional[str] = None


class IngestAcceptedResponse(BaseModel):
    """Response for async processing"""
    status: str = "accepted"
    message: str
    filename: str


class SearchRequest(BaseModel):
    """Request model for similarity search"""
    query: str = Field(..., description="Search query text")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of results")
    filter_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata filters"
    )


class SearchResult(BaseModel):
    """Single search result"""
    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    distance: float


class SearchResponse(BaseModel):
    """Response model for search"""
    query: str
    results: List[SearchResult]
    total_results: int


class CollectionStats(BaseModel):
    """Statistics about the collection"""
    collection_name: str
    total_chunks: int
    total_documents: Optional[int] = None


class HealthStatus(BaseModel):
    """Health check response"""
    status: str
    chromadb: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    detail: Optional[str] = None
    status_code: int


class EmbeddingRequest(BaseModel):
    """Request to embedding API"""
    input: List[str]
    model: str


class EmbeddingResponse(BaseModel):
    """Response from embedding API"""
    data: List[Dict[str, Any]]
    model: str
    usage: Optional[Dict[str, int]] = None

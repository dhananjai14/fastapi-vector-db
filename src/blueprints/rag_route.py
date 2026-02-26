from fastapi import APIRouter
from fastapi import UploadFile, File, Query
from fastapi.responses import JSONResponse

from config import settings
from container.rag_dependedncy_container import ServiceContainer
from utils.logger_config import get_logger
logger = get_logger()

router_rag = APIRouter()

# Global service container
container: ServiceContainer = ServiceContainer()


# Health and Monitoring Endpoints
@router_rag.get("/rag/health", tags=["rag"])
async def health_check():
    """
    Health check endpoint
    
    Returns:
        Health status including ChromaDB connection status
    """
    health_status = container.health_controller.check_health() # type: ignore
    
    if health_status.status == "healthy":
        return health_status
    else:
        return JSONResponse(
            status_code=503,
            content=health_status.model_dump()
        )


# Document Ingestion Endpoints
@router_rag.post("/rag/ingest", tags=["rag"])
async def ingest_document(
    file: UploadFile = File(...),
):
    """
    Ingest a document for processing
    Args:
        file: The document file to process
    Returns:
        Processing result or acceptance confirmation
    """
    return container.document_controller.ingest_document( # type: ignore
        file=file,
    )


# Search Endpoints
@router_rag.post("/rag/search", tags=["rag"])
async def search_similar(
    query: str = Query(..., description="Search query text"),
    top_k: int = Query(default=5, ge=1, le=100, description="Number of results"),
    filter_filename: str = Query(default=None, description="Filter by filename")
):
    """
    Search for similar documents
    
    Args:
        query: Search query text
        top_k: Number of results to return (1-100)
        filter_filename: Optional filename filter
        
    Returns:
        Search results with similarity scores
    """
    filter_metadata = None
    if filter_filename:
        filter_metadata = {"filename": filter_filename}
    
    return await container.search_controller.search_similar( # type: ignore
        query=query,
        top_k=top_k,
        filter_metadata=filter_metadata
    )


# Statistics Endpoints
@router_rag.get("/rag/collection/stats", tags=["rag"])
async def collection_stats():
    """
    Get collection statistics
    
    Returns:
        Collection statistics including total chunks
    """
    return container.stats_controller.get_collection_stats() # type: ignore


# Root Endpoint
@router_rag.get("/rag", tags=["rag"])
async def root():
    """
    Root endpoint with API information
    
    Returns:
        API information and available endpoints
    """
    return {
        "service": "Document Ingestion Pipeline",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "rag/health",
            "metrics": "rag/metrics",
            "ingest": "rag/ingest",
            "search": "rag/search",
            "stats": "rag/collection/stats",
            "docs": "rag/docs"
        },
        "configuration": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "embedding_model": settings.embedding_model,
            "collection_name": settings.collection_name
        }
    }



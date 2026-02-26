from typing import Dict, Any
from fastapi import UploadFile, HTTPException
import fitz

from model.rag_model import IngestAcceptedResponse, SearchResponse,CollectionStats, HealthStatus
from services.rag_service import DocumentProcessingService
from config import settings
from utils.logger_config import get_logger

logger = get_logger()


class DocumentController:
    """Controller for document-related operations"""
    
    def __init__(self, processing_service: DocumentProcessingService):
        self.processing_service = processing_service
    
    def ingest_document(
        self,
        file: UploadFile,
    ):
        """
        Handle document ingestion request
        
        Args:
            file: Uploaded file
            
        Returns:
            IngestResponse or IngestAcceptedResponse
        """
        try:
            # Validate file
            content = file.file.read()
            
            if len(content) == 0:
                raise HTTPException(status_code=400, detail="Empty file")
            
            # Check file size
            max_size = settings.max_file_size_mb * 1024 * 1024
            if len(content) > max_size:
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Max size: {settings.max_file_size_mb}MB"
                )
            
            # Prepare metadata
            metadata = {
                "content_type": file.content_type,
                "file_size": len(content)
            }
            

            self.processing_service.process_document(
                content,
                file.filename,  # type: ignore[arg-type]
                metadata
            )
            return IngestAcceptedResponse(
                    message="Document queued for processing",
                    filename=file.filename # type: ignore
                )
                
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in ingest_document: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    def _process_document_task(
        self,
        content: bytes,
        filename: str,
        metadata: Dict[str, Any]
    ):
        """Background task for document processing"""
        try:
            self.processing_service.process_document(
                content,
                filename,
                metadata
            )
            logger.info(f"Background processing completed for: {filename}")
        except Exception as e:
            logger.error(f"Error in background processing for {filename}: {e}")


class SearchController:
    """Controller for search operations"""
    
    def __init__(self, processing_service: DocumentProcessingService):
        self.processing_service = processing_service
    
    async def search_similar(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Dict[str, Any] | None = None
    ) -> SearchResponse:
        """
        Handle similarity search request
        
        Args:
            query: Search query text
            top_k: Number of results
            filter_metadata: Optional metadata filters
            
        Returns:
            SearchResponse
        """
        try:
            if not query or not query.strip():
                raise HTTPException(status_code=400, detail="Query cannot be empty")
            
            if top_k < 1 or top_k > 100:
                raise HTTPException(
                    status_code=400,
                    detail="top_k must be between 1 and 100"
                )
            
            results = self.processing_service.search_similar(
                query=query,
                top_k=top_k,
                filter_metadata=filter_metadata
            )
            
            return SearchResponse(
                query=query,
                results=results,
                total_results=len(results)
            )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in search: {e}")
            raise HTTPException(status_code=500, detail=str(e))


class StatsController:
    """Controller for statistics operations"""
    
    def __init__(self, processing_service: DocumentProcessingService):
        self.processing_service = processing_service
    
    def get_collection_stats(self) -> CollectionStats:
        """
        Get collection statistics
        
        Returns:
            CollectionStats
        """
        try:
            stats = self.processing_service.get_collection_stats()
            return CollectionStats(**stats)
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            raise HTTPException(status_code=500, detail=str(e))


class HealthController:
    """Controller for health check operations"""
    
    def __init__(self, processing_service: DocumentProcessingService):
        self.processing_service = processing_service
    
    def check_health(self) -> HealthStatus:
        """
        Perform health check
        
        Returns:
            HealthStatus
        """
        try:
            is_healthy = self.processing_service.health_check()
            
            if is_healthy:
                return HealthStatus(
                    status="healthy",
                    chromadb="connected"
                )
            else:
                return HealthStatus(
                    status="unhealthy",
                    chromadb="disconnected"
                )
                
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return HealthStatus(
                status="unhealthy",
                chromadb="error"
            )

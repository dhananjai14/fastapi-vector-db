from config import settings

from services.rag_service import (
    DocumentProcessingService,
    OverlappingChunkingStrategy,
    OnlineEmbeddingService,
    ChromaDBVectorStore
)
from controller.rag_controller import (
    DocumentController,
    SearchController,
    StatsController,
    HealthController
)

# Dependency Injection Container
class ServiceContainer:
    """Container for managing service dependencies"""
    
    def __init__(self):
        # Initialize services
        self.chunking_strategy = OverlappingChunkingStrategy(
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap
        )
        
        self.embedding_service = OnlineEmbeddingService()
        self.vector_store = ChromaDBVectorStore()
        
        # Initialize main processing service
        self.processing_service = DocumentProcessingService(
            chunking_strategy=self.chunking_strategy,
            embedding_service=self.embedding_service,
            vector_store=self.vector_store
        )
        
        # Initialize controllers
        self.document_controller = DocumentController(self.processing_service)
        self.search_controller = SearchController(self.processing_service)
        self.stats_controller = StatsController(self.processing_service)
        self.health_controller = HealthController(self.processing_service)
    
    async def cleanup(self):
        """Cleanup resources"""
        self.processing_service.close()
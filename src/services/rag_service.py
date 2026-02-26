import hashlib
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from abc import ABC, abstractmethod
import traceback 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import chromadb
from chromadb.config import Settings as ChromaSettings

from config import settings
from model.rag_model import Document, ChunkData, DocumentMetadata, SearchResult
from utils.logger_config import get_logger
# Configure logging
logger = get_logger()



class IChunkingStrategy(ABC):
    """Interface for text chunking strategies"""
    
    @abstractmethod
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        pass


class OverlappingChunkingStrategy(IChunkingStrategy):
    """Text chunking with overlap strategy"""
    
    def __init__(self, chunk_size: int | None = None, overlap: int | None = None):
        self.chunk_size = chunk_size or settings.chunk_size
        self.overlap = overlap or settings.chunk_overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary if possible
            if end < text_length:
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > self.chunk_size - self.overlap:
                    chunk = chunk[:break_point + 1]
                    end = start + break_point + 1
            
            chunks.append(chunk.strip())
            start = end - self.overlap
            
            if start >= text_length:
                break
        
        logger.info(f"Created {len(chunks)} chunks")
        return chunks


class IEmbeddingService(ABC):
    """Interface for embedding generation services"""
    
    @abstractmethod
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts"""
        pass
    
    @abstractmethod
    def close(self):
        """Cleanup resources"""
        pass


class OnlineEmbeddingService(IEmbeddingService):
    """Service for generating embeddings using online API"""
    
    def __init__(self):
        self.api_key = settings.embedding_api_key
        self.model = settings.embedding_model

    @retry(stop=stop_after_attempt(settings.retry_attempts),
        wait=wait_exponential(multiplier=settings.retry_multiplier, min=1, max=settings.retry_max_wait),
        reraise=True,)
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Google Gemini SDK. Single chunks at a time"""
        try:
            # procecss in batches to handle large number of texts
            

            batch_embeddings = GoogleGenerativeAIEmbeddings(
                    model=self.model,
                    google_api_key=self.api_key # type: ignore
                ).embed_documents(texts)
            
            logger.info(f"Generated {len(batch_embeddings)} embeddings via Gemini SDK")
            return batch_embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings via Gemini SDK: {e}")
            raise
    
    def close(self):
            """No resources to cleanup for online service"""
            pass
    

class IVectorStore(ABC):
    """Interface for vector storage operations"""
    
    @abstractmethod
    def add_chunks(
        self, 
        chunks: List[ChunkData]
    ) -> None:
        """Add chunks to the vector store"""
        pass
    
    @abstractmethod
    def search(
        self, 
        query_embedding: List[float], 
        top_k: int,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search for similar chunks"""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        pass
    
    @abstractmethod
    def delete_document(self, doc_id: str) -> None:
        """Delete a document and its chunks"""
        pass


class ChromaDBVectorStore(IVectorStore):
    """ChromaDB implementation of vector store"""
    
    def __init__(self):
        self.client = chromadb.PersistentClient( # Changed from HttpClient to PersistentClient
            path=settings.vectorDB_path, # Use a local path from settings
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self):
        """Get or create ChromaDB collection"""
        try:
            return self.client.get_or_create_collection(
                name=settings.collection_name,
                metadata={"description": settings.collection_description}
            )
        except Exception as e:
            logger.error(f"Failed to create/get collection: {e}")
            raise
    
    def add_chunks(self, chunks: List[ChunkData]) -> None:
        """Add chunks to ChromaDB"""
        try:
            chunk_ids = [chunk.chunk_id for chunk in chunks]
            embeddings = [chunk.embedding for chunk in chunks]
            documents = [chunk.text for chunk in chunks]
            metadatas = []
            for chunk in chunks:
                m = chunk.metadata.model_dump(exclude_none=True)
                if "custom_metadata" in m and isinstance(m["custom_metadata"], dict):
                    custom = m.pop("custom_metadata")
                    # Merge custom metadata into the top level
                    m.update(custom)
                metadatas.append(m)
            self.collection.add(
                ids=chunk_ids,
                embeddings=embeddings, # type: ignore
                documents=documents,
                metadatas=metadatas 
            )
            
            
            logger.info(f"Added {len(chunks)} chunks to ChromaDB")
            
        except Exception as e:
            logger.error(f"Error adding chunks to ChromaDB: {e}")
            raise
    
    def search(
        self, 
        query_embedding: List[float], 
        top_k: int,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search for similar chunks in ChromaDB"""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata
            )
            
            search_results = []
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0], # type: ignore
                    results['distances'][0]  # type: ignore
                )):
                    search_results.append(SearchResult(
                        chunk_id=results['ids'][0][i],
                        text=doc,
                        metadata=metadata, # type: ignore
                        distance=distance
                    ))
            
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching ChromaDB: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            count = self.collection.count()
            return {
                "collection_name": settings.collection_name,
                "total_chunks": count
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            raise
    
    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks of a document"""
        try:
            self.collection.delete(
                where={"doc_id": doc_id}
            )
            logger.info(f"Deleted document: {doc_id}")
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            raise
    
    def health_check(self) -> bool:
        """Check if ChromaDB is accessible"""
        try:
            self.client.heartbeat()
            return True
        except Exception as e:
            logger.error(f"ChromaDB health check failed: {e}")
            return False



class DocumentProcessingService:
    """Service for processing documents end-to-end"""
    
    def __init__(
        self,
        chunking_strategy: IChunkingStrategy,
        embedding_service: IEmbeddingService,
        vector_store: IVectorStore
    ):
        self.chunking_strategy = chunking_strategy
        self.embedding_service = embedding_service
        self.vector_store = vector_store
    
    def _generate_doc_id(self, content: bytes, filename: str) -> str:
        """Generate unique document ID"""
        doc_hash = hashlib.sha256(content).hexdigest()
        return f"{filename}_{doc_hash[:8]}"
    
    def _decode_content(self, content: bytes) -> str:
        """Decode file content to text"""
        try:
            import fitz
            # Try to decode as PDF first
            doc = fitz.open(stream=content, filetype="pdf")
            text = ""
            for page in doc:
                text += page.get_text() # type: ignore
                return text.strip()

            return content.decode('utf-8')
        except UnicodeDecodeError:
            # Fallback to latin-1
            return content.decode('latin-1')
    
    def process_document(
        self, 
        file_content: bytes, 
        filename: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> Document:
        """
        Process a document: decode, chunk, embed, and store
        
        Args:
            file_content: Raw file content bytes
            filename: Original filename
            metadata: Optional additional metadata
            
        Returns:
            Processed Document object
        """
        try:
            # Decode content
            text = self._decode_content(file_content)
            
            # Generate document ID
            doc_id = self._generate_doc_id(file_content, filename)
            
            # Create base metadata
            doc_metadata = DocumentMetadata(
                filename=filename,
                doc_id=doc_id,
                processed_at=str(datetime.now()),
                custom_metadata=metadata
            )
            
            # Chunk the text
            logger.info(f"Chunking document: {filename}")
            text_chunks = self.chunking_strategy.chunk_text(text)
            doc_metadata.total_chunks = len(text_chunks)
            
            if not text_chunks:
                raise ValueError("No chunks created from document")
            
            # Generate embeddings in batches
            all_embeddings = []
            batch_size = settings.embedding_batch_size
            
            for i in range(0, len(text_chunks), batch_size):
                batch = text_chunks[i:i + batch_size]
                logger.info(f"Generating embeddings for batch {i//batch_size + 1}")
                embeddings =  self.embedding_service.generate_embeddings(batch)
                all_embeddings.extend(embeddings)
            
            # Create chunk objects
            chunks = []
            for i, (text_chunk, embedding) in enumerate(zip(text_chunks, all_embeddings)):
                chunk_metadata = doc_metadata.model_copy()
                chunk_metadata.chunk_index = i
                
                chunk = ChunkData(
                    chunk_id=f"{doc_id}_chunk_{i}",
                    text=text_chunk,
                    embedding=embedding,
                    metadata=chunk_metadata
                )
                chunks.append(chunk)
            
            # Store in vector database
            logger.info(f"Storing {len(chunks)} chunks in vector store")
            self.vector_store.add_chunks(chunks)
            
            logger.info(f"Successfully processed document: {filename}")
            
            # Create and return document object
            document = Document(
                doc_id=doc_id,
                filename=filename,
                content=text,
                metadata=doc_metadata,
                chunks=chunks
            )
            
            return document
            
        except Exception as e:
            detailed_error = traceback.format_exc()
            logger.error(f"Error processing document {filename}: {e}")
            logger.error(f"Detailed error: {detailed_error}")
            raise
    
    def search_similar(
        self, 
        query: str, 
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of search results
        """
        try:
            # Generate query embedding
            query_embeddings = self.embedding_service.generate_embeddings([query])
            query_embedding = query_embeddings[0]
            
            # Search in vector store
            results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                filter_metadata=filter_metadata
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error in search: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return self.vector_store.get_stats()
    
    def health_check(self) -> bool:
        """Check if vector store is healthy"""
        if isinstance(self.vector_store, ChromaDBVectorStore):
            return self.vector_store.health_check()
        return True
    
    def close(self):
        """Cleanup resources"""
        self.embedding_service.close()

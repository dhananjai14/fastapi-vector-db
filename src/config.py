import os
from dotenv import load_dotenv
from pydantic import SecretStr
load_dotenv()


from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application configuration settings"""
    
    # VectorDB Configuration
    vectorDB_host: str = ""
    vectorDB_port: int = 8000
    vectorDB_path: str = r"/media/d/Personal/projects/ControlCoverageApp/vector_store"
    
    # Embedding API Configuration
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "")
    embedding_batch_size: int = 50
    embedding_timeout: int = 30
    
    # Document Processing Configuration
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # vectorDBDB Collection Configuration
    collection_name: str = "documents"
    collection_description: str = "Document embeddings collection"
    
    # Performance Configuration
    max_file_size_mb: int = 100
    http_client_timeout: int = 30

    # Retry settings
    retry_attempts: int = 5
    retry_multiplier: float = 1.0
    retry_min_wait: float = 1.0
    retry_max_wait: float = 10.0


# Global settings instance
settings = Settings()
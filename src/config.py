import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """全局配置"""
    
    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    
    # Embedding
    EMBEDDING_BASE_URL: str = os.getenv("EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v2")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    
    # DashScope Rerank (qwen3-rerank)
    DASHSCOPE_API_KEY: str = os.getenv("DASHSCOPE_API_KEY", "")
    DASHSCOPE_RERANK_MODEL: str = os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3-rerank")
    RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "10"))
    RERANK_INSTRUCTION: str = os.getenv("RERANK_INSTRUCTION", "Given a web search query, retrieve relevant passages that answer the query.")
    
    # Milvus
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: str = os.getenv("MILVUS_PORT", "19530")
    MILVUS_COLLECTION: str = os.getenv("MILVUS_COLLECTION", "rag_documents")
    MILVUS_URI: str = ""
    
    # PostgreSQL
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "rag_db")
    POSTGRES_URI: str = ""
    
    def __init__(self):
        self.MILVUS_URI = f"http://{self.MILVUS_HOST}:{self.MILVUS_PORT}"
        self.POSTGRES_URI = f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
    
    # 词表路径
    VOCAB_PATH: str = os.getenv("VOCAB_PATH", "data/vocab.json")
    
    # 分块配置
    CHUNK_SIZES: dict = {
        "l1": {
            "chunk_size": int(os.getenv("L1_CHUNK_SIZE", "2000")),
            "chunk_overlap": int(os.getenv("L1_CHUNK_OVERLAP", "200")),
        },
        "l2": {
            "chunk_size": int(os.getenv("L2_CHUNK_SIZE", "1000")),
            "chunk_overlap": int(os.getenv("L2_CHUNK_OVERLAP", "100")),
        },
        "l3": {
            "chunk_size": int(os.getenv("L3_CHUNK_SIZE", "500")),
            "chunk_overlap": int(os.getenv("L3_CHUNK_OVERLAP", "50")),
        },
    }
    
    # 检索配置
    RETRIEVAL_CONFIG: dict = {
        "initial_top_k": int(os.getenv("INITIAL_TOP_K", "50")),
        "rrf_top_k": int(os.getenv("RRF_TOP_K", "30")),
        "rerank_top_n": int(os.getenv("RERANK_TOP_N", "10")),
        "expanded_top_k": int(os.getenv("EXPANDED_TOP_K", "30")),
        "final_context_docs": int(os.getenv("FINAL_CONTEXT_DOCS", "5")),
    }
    
    # Auto-merging 配置
    AUTO_MERGE_CONFIG: dict = {
        "merge_threshold": int(os.getenv("MERGE_THRESHOLD", "3")),
        "target_level": os.getenv("MERGE_TARGET_LEVEL", "l1"),
    }
    
    # 打分配置
    GRADE_CONFIG: dict = {
        "threshold": float(os.getenv("GRADE_THRESHOLD", "0.7")),
    }
    
    # 查询重写配置
    REWRITE_CONFIG: dict = {
        "default_strategy": os.getenv("DEFAULT_REWRITE_STRATEGY", "hyde"),
        "strategies": ["step_back", "hyde", "complex"],
    }


settings = Settings()
"""
RAG 系统全局配置模块

本模块负责加载和管理整个 RAG 系统所需的配置参数，包括：
- OpenAI API 配置（模型、密钥、基础 URL）
- Embedding 服务配置（向量模型、维度）
- DashScope Rerank 配置（重排序模型）
- Milvus 向量数据库配置
- PostgreSQL 关系型数据库配置
- 文档分块配置（三层分块策略）
- 检索与重排序配置
- Auto-merging 配置
- 查询重写配置

配置优先级：环境变量 > 默认值
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()


class Settings:
    """
    全局配置类
    
    集中管理 RAG 系统的所有配置参数，包括：
    - LLM 和 Embedding 服务配置
    - 向量数据库和关系型数据库连接
    - 文档处理策略（分块大小、重叠）
    - 检索和重排序参数
    - Auto-merging 和查询重写策略
    
    注意：
    - 所有配置都支持通过环境变量覆盖
    - MILVUS_URI 和 POSTGRES_URI 在 __init__ 中动态拼接
    - 类属性在类定义时求值，实例属性在初始化时求值
    """
    
    # ==================== OpenAI LLM 配置 ====================
    # OpenAI API 密钥，用于调用 GPT 等模型
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    # 使用的 OpenAI 模型名称
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    # OpenAI API 基础 URL，支持自定义代理或兼容接口
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    
    # ==================== Embedding 向量服务配置 ====================
    # Embedding 服务基础 URL，默认使用阿里云 DashScope
    EMBEDDING_BASE_URL: str = os.getenv("EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    # Embedding 模型名称
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v2")
    # 向量维度，不同模型可能有不同维度
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    
    # ==================== DashScope Rerank 重排序配置 ====================
    # DashScope API 密钥，用于调用 Rerank 服务
    DASHSCOPE_API_KEY: str = os.getenv("DASHSCOPE_API_KEY", "")
    # Rerank 模型名称
    DASHSCOPE_RERANK_MODEL: str = os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3-rerank")
    # Rerank 后返回的 top N 结果数量
    RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "10"))
    # Rerank 指令，指导模型如何进行重排序
    RERANK_INSTRUCTION: str = os.getenv("RERANK_INSTRUCTION", "Given a web search query, retrieve relevant passages that answer the query.")
    
    # ==================== Milvus 向量数据库配置 ====================
    # Milvus 服务器地址
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    # Milvus 服务端口
    MILVUS_PORT: str = os.getenv("MILVUS_PORT", "19530")
    # Milvus 集合名称，用于存储文档向量
    MILVUS_COLLECTION: str = os.getenv("MILVUS_COLLECTION", "rag_documents")
    # Milvus 连接 URI（在 __init__ 中拼接）
    MILVUS_URI: str = ""
    
    # ==================== PostgreSQL 关系型数据库配置 ====================
    # PostgreSQL 服务器地址
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
    # PostgreSQL 服务端口
    POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5432")
    # PostgreSQL 用户名
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "postgres")
    # PostgreSQL 密码
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "postgres")
    # PostgreSQL 数据库名
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "rag_db")
    # PostgreSQL 连接 URI（在 __init__ 中拼接）
    POSTGRES_URI: str = ""
    
    def __init__(self):
        """
        初始化配置实例
        
        注意：
        - 动态拼接 MILVUS_URI 和 POSTGRES_URI
        - 这些 URI 需要在实例化后才能使用
        """
        self.MILVUS_URI = f"http://{self.MILVUS_HOST}:{self.MILVUS_PORT}"
        self.POSTGRES_URI = f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
    
    # ==================== 词表路径配置 ====================
    # BM25 词表文件的存储路径
    VOCAB_PATH: str = os.getenv("VOCAB_PATH", "data/vocab.json")
    
    # ==================== 文档分块配置 ====================
    # 三层分块策略：
    # L1: 大块（父块，用于提供完整上下文）
    # L2: 中块（父块，用于 auto-merging）
    # L3: 小块（叶子块，用于向量检索）
    CHUNK_SIZES: dict = {
        "l1": {
            # L1 块大小（字符数）
            "chunk_size": int(os.getenv("L1_CHUNK_SIZE", "2000")),
            # L1 块重叠大小（字符数），重叠有助于保持上下文连贯性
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
    
    # ==================== 检索配置 ====================
    # 控制检索流程各阶段的参数
    RETRIEVAL_CONFIG: dict = {
        # 初次检索返回的 top K 结果数量
        "initial_top_k": int(os.getenv("INITIAL_TOP_K", "50")),
        # RRF（Reciprocal Rank Fusion）融合后保留的 top K 结果
        "rrf_top_k": int(os.getenv("RRF_TOP_K", "30")),
        # Rerank 精排后保留的 top N 结果
        "rerank_top_n": int(os.getenv("RERANK_TOP_N", "10")),
        # 查询重写后二次检索返回的 top K 结果
        "expanded_top_k": int(os.getenv("EXPANDED_TOP_K", "30")),
        # 最终用于生成答案的上下文文档数量
        "final_context_docs": int(os.getenv("FINAL_CONTEXT_DOCS", "5")),
    }
    
    # ==================== Auto-merging 配置 ====================
    # 控制自动合并策略的参数
    AUTO_MERGE_CONFIG: dict = {
        # 合并阈值：同一父块下命中的子块数量达到此值时触发合并
        "merge_threshold": int(os.getenv("MERGE_THRESHOLD", "2")),
        # 合并目标层级：合并到哪一层级（l1 或 l2）
        "target_level": os.getenv("MERGE_TARGET_LEVEL", "l1"),
    }
    
    # ==================== 打分配置 ====================
    # 文档相关性打分的阈值
    GRADE_CONFIG: dict = {
        # 相关性阈值，高于此分数认为文档相关
        "threshold": float(os.getenv("GRADE_THRESHOLD", "0.7")),
    }
    
    # ==================== 查询重写配置 ====================
    # 控制查询重写策略的参数
    REWRITE_CONFIG: dict = {
        # 默认使用的重写策略：step_back（上位问题）、hyde（假设文档）、complex（问题分解）
        "default_strategy": os.getenv("DEFAULT_REWRITE_STRATEGY", "hyde"),
        # 支持的所有重写策略列表
        "strategies": ["step_back", "hyde", "complex"],
    }
    
    # ==================== 对话记忆配置 ====================
    # 控制对话历史上下文的使用
    MEMORY_CONFIG: dict = {
        # 是否启用对话记忆功能
        "enabled": os.getenv("MEMORY_ENABLED", "true").lower() == "true",
        # 获取最近的消息数量（用于完整保留）
        "recent_messages": int(os.getenv("MEMORY_RECENT_MESSAGES", "6")),
        # 早期对话是否生成摘要（节省 Token）
        "use_summary": os.getenv("MEMORY_USE_SUMMARY", "true").lower() == "true",
        # 摘要生成的消息阈值（超过此数量的早期消息会生成摘要）
        "summary_threshold": int(os.getenv("MEMORY_SUMMARY_THRESHOLD", "10")),
        # 最大历史消息数量（防止上下文过长）
        "max_history_messages": int(os.getenv("MEMORY_MAX_HISTORY", "20")),
    }

    STRUCTURED_MEMORY_CONFIG: dict = {
        "enabled": os.getenv("STRUCTURED_MEMORY_ENABLED", "true").lower() == "true",
        "similarity_threshold": float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.85")),
        "max_memories_per_session": int(os.getenv("MEMORY_MAX_PER_SESSION", "200")),
        "retrieval_top_k": int(os.getenv("MEMORY_RETRIEVAL_TOP_K", "10")),
        "extraction_min_messages": int(os.getenv("MEMORY_EXTRACTION_MIN_MESSAGES", "2")),
        "milvus_collection": os.getenv("MEMORY_MILVUS_COLLECTION", "rag_memories"),
    }


# 创建全局配置实例，供整个系统使用
settings = Settings()
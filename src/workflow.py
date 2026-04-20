from typing import TypedDict, List, Optional, Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import json

from src.config import settings
from src.models import RetrievalResult, RewriteResult, RewriteStrategy, GradeResponse, HierarchicalChunk, ChunkLevel
from src.retriever import Retriever
from src.auto_merge import AutoMerger
from src.embedding_service import EmbeddingService
from src.chat_store import ChatStore
from src.prompts import (
    GRADE_PROMPT,
    STEP_BACK_PROMPT,
    HYDE_PROMPT,
    COMPLEX_REWRITE_PROMPT,
    GENERATE_ANSWER_PROMPT,
    GRADE_ANSWER_PROMPT,
)


class GraphState(TypedDict):
    """图状态"""
    question: str
    session_id: Optional[str]
    
    rewrite_query: Optional[str]
    step_back_question: Optional[str]
    hypothetical_doc: Optional[str]
    
    initial_results: Optional[List[RetrievalResult]]
    expanded_results: Optional[List[RetrievalResult]]
    
    grade_result: Optional[GradeResponse]
    
    context: Optional[str]
    answer: Optional[str]
    
    rewrite_strategy: Optional[str]
    
    is_chitchat: bool
    chitchat_answer: Optional[str]


class RAGWorkflow:
    """RAG LangGraph 工作流"""
    
    def __init__(self):
        self.retriever = Retriever()
        self.auto_merger = AutoMerger()
        self.embedding_service = EmbeddingService()
        self.chat_store = ChatStore()
        self.chat_store.init_engine()
        
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
            temperature=0,
        )
        
        self.app = self._build_graph()
    
    def _build_graph(self):
        """构建 LangGraph 图"""
        workflow = StateGraph(GraphState)
        
        workflow.add_node("classify_intent", self.classify_intent)
        workflow.add_node("chitchat", self.chitchat)
        workflow.add_node("retrieve_initial", self.retrieve_initial)
        workflow.add_node("grade_documents", self.grade_documents)
        workflow.add_node("rewrite_question", self.rewrite_question)
        workflow.add_node("retrieve_expanded", self.retrieve_expanded)
        workflow.add_node("generate_answer", self.generate_answer)
        
        workflow.set_entry_point("classify_intent")
        
        workflow.add_conditional_edges(
            "classify_intent",
            self.route_intent,
            {
                "chitchat": "chitchat",
                "rag": "retrieve_initial",
            },
        )
        
        workflow.add_edge("chitchat", END)
        
        workflow.add_edge("retrieve_initial", "grade_documents")
        
        workflow.add_conditional_edges(
            "grade_documents",
            self.route_after_grading,
            {
                "generate": "generate_answer",
                "rewrite": "rewrite_question",
            },
        )
        
        workflow.add_edge("rewrite_question", "retrieve_expanded")
        workflow.add_edge("retrieve_expanded", "generate_answer")
        workflow.add_edge("generate_answer", END)
        
        return workflow.compile()
    
    def classify_intent(self, state: GraphState) -> dict:
        """意图分类：闲聊 vs RAG 问答"""
        question = state["question"]
        
        messages = [
            SystemMessage(content="你是一个意图分类专家。判断用户的问题是闲聊还是需要检索文档回答的专业问题。返回 JSON：{\"is_chitchat\": true/false, \"reason\": \"理由\"}"),
            HumanMessage(content=f"用户问题：{question}\n\n请判断意图类型。"),
        ]
        
        response = self.llm.invoke(messages)
        
        try:
            result = json.loads(response.content)
            is_chitchat = result.get("is_chitchat", False)
        except:
            is_chitchat = False
        
        return {"is_chitchat": is_chitchat}
    
    def route_intent(self, state: GraphState) -> Literal["chitchat", "rag"]:
        """路由：闲聊 or RAG"""
        if state["is_chitchat"]:
            return "chitchat"
        return "rag"
    
    def chitchat(self, state: GraphState) -> dict:
        """闲聊处理"""
        question = state["question"]
        
        messages = [
            SystemMessage(content="你是一个友好的助手。用户正在和你闲聊，请自然、友好地回应。"),
            HumanMessage(content=question),
        ]
        
        response = self.llm.invoke(messages)
        
        return {"chitchat_answer": response.content}
    
    async def retrieve_initial(self, state: GraphState) -> dict:
        """初次召回节点"""
        query = state["question"]
        
        query_vectors = self.embedding_service.get_vectors(query)
        
        results = self.retriever.retrieve_documents(
            query=query,
            query_dense_vector=query_vectors["dense"],
            query_sparse_vector=query_vectors["sparse"],
        )
        
        if not results:
            return {
                "initial_results": results,
                "context": "",
            }
        
        parent_ids = set()
        for result in results:
            if result.parent_id:
                parent_ids.add(result.parent_id)
        
        parent_chunks = await self._get_parent_chunks_from_db(list(parent_ids))
        
        merged_chunks = self.auto_merger.merge(results, parent_chunks)
        
        context = "\n\n".join([chunk.content for chunk in merged_chunks])
        
        return {
            "initial_results": results,
            "context": context,
        }
    
    def grade_documents(self, state: GraphState) -> dict:
        """相关性打分节点"""
        question = state["question"]
        context = state["context"]
        
        structured_llm = self.llm.with_structured_output(GradeResponse)
        
        messages = GRADE_PROMPT.format_messages(
            question=question,
            document=context,
        )
        
        grade_result = structured_llm.invoke(messages)
        
        return {"grade_result": grade_result}
    
    def route_after_grading(self, state: GraphState) -> Literal["generate", "rewrite"]:
        """打分后路由"""
        if state["grade_result"].relevance == "yes":
            return "generate"
        else:
            return "rewrite"
    
    def rewrite_question(self, state: GraphState) -> dict:
        """查询重写节点"""
        question = state["question"]
        strategy = settings.REWRITE_CONFIG["default_strategy"]
        
        if strategy == "step_back":
            messages = STEP_BACK_PROMPT.format_messages(question=question)
            response = self.llm.invoke(messages)
            return {
                "step_back_question": response.content,
                "rewrite_strategy": "step_back",
            }
        
        elif strategy == "hyde":
            messages = HYDE_PROMPT.format_messages(question=question)
            response = self.llm.invoke(messages)
            return {
                "hypothetical_doc": response.content,
                "rewrite_strategy": "hyde",
            }
        
        else:
            messages = COMPLEX_REWRITE_PROMPT.format_messages(question=question)
            response = self.llm.invoke(messages)
            return {
                "rewrite_query": response.content,
                "rewrite_strategy": "complex",
            }
    
    async def retrieve_expanded(self, state: GraphState) -> dict:
        """二次召回节点"""
        if state["rewrite_strategy"] == "hyde" and state.get("hypothetical_doc"):
            query = state["hypothetical_doc"]
        elif state["rewrite_strategy"] == "step_back" and state.get("step_back_question"):
            query = state["step_back_question"]
        elif state.get("rewrite_query"):
            query = state["rewrite_query"]
        else:
            query = state["question"]
        
        query_vectors = self.embedding_service.get_vectors(query)
        
        results = self.retriever.retrieve_documents(
            query=query,
            query_dense_vector=query_vectors["dense"],
            query_sparse_vector=query_vectors["sparse"],
            top_k=settings.RETRIEVAL_CONFIG["expanded_top_k"],
        )
        
        if not results:
            return {
                "expanded_results": [],
                "context": "",
            }
        
        parent_ids = set()
        for result in results:
            if result.parent_id:
                parent_ids.add(result.parent_id)
        
        parent_chunks = await self._get_parent_chunks_from_db(list(parent_ids))
        
        merged_chunks = self.auto_merger.merge(results, parent_chunks)
        
        final_top_k = settings.RETRIEVAL_CONFIG["final_context_docs"]
        selected_chunks = merged_chunks[:final_top_k]
        
        context = "\n\n".join([chunk.content for chunk in selected_chunks])
        
        return {
            "expanded_results": selected_chunks,
            "context": context,
        }
    
    def generate_answer(self, state: GraphState) -> dict:
        """答案生成节点"""
        question = state["question"]
        context = state["context"]
        
        messages = GENERATE_ANSWER_PROMPT.format_messages(
            context=context,
            question=question,
        )
        
        response = self.llm.invoke(messages)
        
        return {"answer": response.content}
    
    async def _get_parent_chunks_from_db(self, chunk_ids: List[str]) -> dict:
        """从数据库获取父块并转换为 HierarchicalChunk"""
        if not chunk_ids:
            return {}
        
        orm_chunks = await self.chat_store.get_parent_chunks(chunk_ids)
        
        pydantic_chunks = {}
        for chunk_id, orm_chunk in orm_chunks.items():
            pydantic_chunks[chunk_id] = HierarchicalChunk(
                chunk_id=orm_chunk.chunk_id,
                content=orm_chunk.content,
                chunk_level=ChunkLevel(orm_chunk.chunk_level),
                parent_id=orm_chunk.parent_id,
                child_ids=orm_chunk.child_ids or [],
                metadata=orm_chunk.extra_data or {},
            )
        
        return pydantic_chunks
    
    async def invoke(self, question: str, session_id: Optional[str] = None) -> dict:
        """
        调用工作流
        
        Args:
            question: 用户问题
            session_id: 会话 ID
        
        Returns:
            {"answer": "...", "context": "...", ...}
        """
        await self.chat_store.create_tables()
        
        if not session_id:
            session_id = await self.chat_store.create_session(title=question[:30])
        
        await self.chat_store.add_message(
            session_id=session_id,
            role="user",
            content=question,
        )
        
        initial_state = {
            "question": question,
            "session_id": session_id,
        }
        
        result = await self.app.ainvoke(initial_state)
        
        if result.get("is_chitchat"):
            answer = result.get("chitchat_answer", "")
        else:
            answer = result.get("answer", "")
        
        await self.chat_store.add_message(
            session_id=session_id,
            role="assistant",
            content=answer,
            metadata={
                "is_chitchat": result.get("is_chitchat", False),
                "initial_results": len(result.get("initial_results", [])),
                "expanded_results": len(result.get("expanded_results", [])),
                "rewrite_strategy": result.get("rewrite_strategy"),
            },
        )
        
        return result
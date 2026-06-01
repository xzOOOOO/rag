"""
查询重写模块

负责查询重写逻辑：
- 动态策略选择（simple / step_back / hyde / complex）
- 基于反馈的查询修正
- 三种重写策略的执行

注意：该模块在二次召回流程中被调用，feedback 一定存在。
"""
from langchain_openai import ChatOpenAI

from src.config import settings
from src.models import StrategySelectResponse
from src.prompts import (
    STEP_BACK_PROMPT,
    HYDE_PROMPT,
    COMPLEX_REWRITE_PROMPT,
    STRATEGY_SELECT_PROMPT,
    FEEDBACK_REWRITE_PROMPT,
)
from src.logger import setup_logger

logger = setup_logger("rag.rewriter")


def _select_strategy(llm: ChatOpenAI, question: str, feedback: str) -> str:
    """根据问题和反馈动态选择重写策略"""
    try:
        structured_llm = llm.with_structured_output(StrategySelectResponse, method="json_mode")
        messages = STRATEGY_SELECT_PROMPT.format_messages(question=question)
        result = structured_llm.invoke(messages)
        strategy_raw = result.strategy
        
        strategy_map = {
            "simple": "simple",
            "step_back": "step_back",
            "hyde": "hyde",
            "complex_decompose": "complex",
        }
        mapped = strategy_map.get(strategy_raw)
        if not mapped:
            logger.warning("策略选择结果无效: %s，回退到默认策略", strategy_raw)
            return settings.REWRITE_CONFIG["default_strategy"]
        return mapped
    except Exception as e:
        logger.warning("策略选择失败: %s，回退到默认策略", str(e))
        return settings.REWRITE_CONFIG["default_strategy"]


def _rewrite_step_back(llm: ChatOpenAI, question: str, feedback: str) -> dict:
    """Step-back 策略：生成更抽象的上位问题"""
    messages = FEEDBACK_REWRITE_PROMPT.format_messages(question=question, feedback=feedback)
    rewrite_result = llm.invoke(messages).content
    
    step_back_messages = STEP_BACK_PROMPT.format_messages(question=rewrite_result)
    step_back_result = llm.invoke(step_back_messages).content
    
    return {
        "step_back_question": step_back_result,
        "rewrite_query": rewrite_result,
        "rewrite_strategy": "step_back",
    }


def _rewrite_hyde(llm: ChatOpenAI, question: str, feedback: str) -> dict:
    """HyDE 策略：生成假设文档辅助检索"""
    messages = FEEDBACK_REWRITE_PROMPT.format_messages(question=question, feedback=feedback)
    rewrite_result = llm.invoke(messages).content
    
    hyde_messages = HYDE_PROMPT.format_messages(question=rewrite_result)
    hypothetical_doc = llm.invoke(hyde_messages).content
    
    return {
        "hypothetical_doc": hypothetical_doc,
        "rewrite_query": rewrite_result,
        "rewrite_strategy": "hyde",
    }


def _rewrite_complex(llm: ChatOpenAI, question: str, feedback: str) -> dict:
    """Complex 策略：将复杂问题分解为子问题"""
    messages = FEEDBACK_REWRITE_PROMPT.format_messages(question=question, feedback=feedback)
    rewrite_result = llm.invoke(messages).content
    
    complex_messages = COMPLEX_REWRITE_PROMPT.format_messages(question=rewrite_result)
    decomposed = llm.invoke(complex_messages).content
    
    return {
        "rewrite_query": decomposed,
        "rewrite_strategy": "complex",
    }


def _rewrite_simple(llm: ChatOpenAI, question: str, feedback: str) -> dict:
    """Simple 策略：根据反馈直接修正查询"""
    messages = FEEDBACK_REWRITE_PROMPT.format_messages(question=question, feedback=feedback)
    rewrite_result = llm.invoke(messages).content
    
    return {
        "rewrite_query": rewrite_result,
        "rewrite_strategy": "simple",
    }


def rewrite(llm: ChatOpenAI, question: str, feedback: str = "") -> dict:
    """
    重写查询
    根据打分反馈动态选择重写策略并执行。
    """
    logger.info("正在重写问题，反馈: %s", feedback[:80] if feedback else "无")
    
    strategy = _select_strategy(llm, question, feedback)
    logger.info("动态选择策略: %s", strategy)
    
    strategy_funcs = {
        "step_back": _rewrite_step_back,
        "hyde": _rewrite_hyde,
        "complex": _rewrite_complex,
        "simple": _rewrite_simple,
    }
    
    func = strategy_funcs.get(strategy, _rewrite_simple)
    return func(llm, question, feedback)

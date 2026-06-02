"""
轻量级请求追踪工具。

本模块使用 contextvars 保存每个请求的追踪状态，
这样 FastAPI 请求和异步 LangGraph 节点可以共享同一个 trace，
不需要在每个函数签名里手动传递参数。
"""
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Dict, Optional


# 当前请求的唯一 ID，用 ContextVar 保证异步环境下每个请求独立
_current_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
# 当前请求的追踪档案，包含时间、步骤、元数据等
_current_trace: ContextVar[Optional[Dict[str, Any]]] = ContextVar("trace", default=None)


def new_request_id() -> str:
    """生成一个新的请求唯一 ID（32 位十六进制字符串）。"""
    return uuid.uuid4().hex


def get_request_id() -> str:
    """获取当前请求的 ID，如果没有则返回 '-' 作为兜底。"""
    return _current_request_id.get() or "-"


def set_request_id(request_id: str):
    """
    设置当前请求的 ID。
    返回一个 token，用于后续 reset_request_id 恢复上下文。
    """
    return _current_request_id.set(request_id)


def reset_request_id(token) -> None:
    """用 token 恢复 request_id 的上下文，避免请求结束后污染下一个请求。"""
    _current_request_id.reset(token)


def create_trace(request_id: Optional[str] = None, operation: str = "rag_request") -> Dict[str, Any]:
    """
    创建一个新的追踪档案。

    参数：
        request_id: 请求 ID，不传则自动获取当前上下文中的 ID
        operation: 操作类型，比如 rag_request、health_check 等

    返回：
        包含 request_id、operation、started_at、spans、metadata 的字典
    """
    return {
        "request_id": request_id or get_request_id(),
        "operation": operation,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "spans": [],
        "metadata": {},
    }


def get_trace() -> Optional[Dict[str, Any]]:
    """从当前上下文中获取 trace 档案。"""
    return _current_trace.get()


def set_trace(trace: Dict[str, Any]):
    """
    将 trace 档案写入当前上下文。
    返回一个 token，用于后续 reset_trace 恢复上下文。
    """
    return _current_trace.set(trace)


def reset_trace(token) -> None:
    """用 token 恢复 trace 的上下文，避免请求结束后污染下一个请求。"""
    _current_trace.reset(token)


def add_trace_metadata(**fields: Any) -> None:
    """
    往当前 trace 的 metadata 里追加自定义字段。

    使用示例：
        add_trace_metadata(retriever="dense", top_k=5, model="gpt-4")
    """
    trace = get_trace()
    if trace is None:
        return
    trace.setdefault("metadata", {}).update(fields)


def record_span(
    name: str,
    duration_ms: float,
    status: str = "ok",
    **fields: Any,
) -> None:
    """
    记录一个执行步骤（span）的耗时和状态。

    参数：
        name: 步骤名称，比如 "retrieval"、"llm_generation"
        duration_ms: 耗时（毫秒）
        status: 状态，默认 "ok"，出错可以传 "error"
        **fields: 额外字段，比如 documents_count=5、error_msg="..."

    使用示例：
        start = start_timer()
        # ... 执行检索 ...
        record_span("retrieval", elapsed_ms(start), documents_count=5)
    """
    trace = get_trace()
    if trace is None:
        return

    span = {
        "name": name,
        "duration_ms": round(duration_ms, 2),
        "status": status,
    }
    # 只把值不为 None 的字段加进去，避免 trace 里出现脏数据
    span.update({key: value for key, value in fields.items() if value is not None})
    trace.setdefault("spans", []).append(span)


def start_timer() -> float:
    """启动一个高精度计时器，返回当前时间戳。"""
    return time.perf_counter()


def elapsed_ms(started_at: float) -> float:
    """计算从 started_at 到现在经过了多少毫秒。"""
    return (time.perf_counter() - started_at) * 1000


def summarize_trace(trace: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    汇总 trace 档案，计算总耗时，返回一份完整的报告。

    返回结构示例：
        {
            "request_id": "a3f7b2c8...",
            "operation": "rag_request",
            "total_duration_ms": 920.50,
            "spans": [...],
            "metadata": {...}
        }
    """
    if not trace:
        return {}

    spans = trace.get("spans", [])
    total_duration_ms = round(sum(span.get("duration_ms", 0) for span in spans), 2)
    return {
        "request_id": trace.get("request_id"),
        "operation": trace.get("operation"),
        "total_duration_ms": total_duration_ms,
        "spans": spans,
        "metadata": trace.get("metadata", {}),
    }

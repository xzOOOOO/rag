import logging
import sys
from pathlib import Path

from src.observability import get_request_id


class RequestIdFilter(logging.Filter):
    """
    请求 ID 过滤器：自动为每条日志记录注入当前请求的 request_id

    原理：
    - 继承 logging.Filter，在日志记录被输出前执行
    - 从 observability 上下文中获取当前 request_id
    - 把 request_id 作为属性附加到日志记录对象上
    - 这样 formatter 就可以在日志格式中引用 %(request_id)s

    注意：
    - 如果没有活跃的请求上下文，get_request_id() 返回 "-"
    - 该过滤器需要添加到 logger 的 handler 上才能生效
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # 从当前上下文中获取 request_id，注入到日志记录中
        record.request_id = get_request_id()
        return True


def setup_logger(
    name: str = "rag",
    log_level: str = "INFO",
    log_file: str = "../logs/rag.log",
    enable_console: bool = True,
    enable_file: bool = True,
) -> logging.Logger:
    """
    配置并返回一个带有 request_id 追踪的日志记录器

    参数：
        name: 日志记录器名称
        log_level: 日志级别，默认 INFO
        log_file: 日志文件路径
        enable_console: 是否输出到控制台
        enable_file: 是否输出到文件

    返回：
        配置好的 logging.Logger 实例

    日志格式：
        时间 | 级别 | request_id | 模块名 | 函数名:行号 | 消息
        示例：
        2024-01-01 12:00:00 | INFO     | a3f7b2c8... | rag.api | chat:156 | 请求处理完成

    注意：
    - 如果 logger 已经有 handler，直接返回（避免重复添加）
    - 所有 handler 都会附加 RequestIdFilter，确保每条日志都有 request_id
    """
    logger = logging.getLogger(name)

    # 避免重复配置：如果已经有 handler，直接返回
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 创建 request_id 过滤器实例
    request_filter = RequestIdFilter()

    # 定义日志格式：包含时间、级别、request_id、模块、函数、行号、消息
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(request_id)s | %(name)s | %(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 配置控制台输出（标准输出）
    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.addFilter(request_filter)  # 附加 request_id 过滤器
        logger.addHandler(console_handler)

    # 配置文件输出
    if enable_file:
        log_path = Path(log_file)
        # 自动创建日志目录（如果不存在）
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(request_filter)  # 附加 request_id 过滤器
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "rag") -> logging.Logger:
    """获取指定名称的日志记录器（不配置，直接获取已存在的）。"""
    return logging.getLogger(name)

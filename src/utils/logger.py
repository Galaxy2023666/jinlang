from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logger(name: str = "jinlang", level: int = logging.INFO,
                 log_file: str | None = None) -> logging.Logger:
    """配置日志，支持控制台+文件双输出

    同时配置 root logger，确保所有子模块（logging.getLogger(__name__)）都能输出。
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 清除已有 handler，避免重复
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 文件输出
    if log_file:
        log_path = Path(log_file)
    else:
        log_dir = Path("output/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "optimization.log"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8", mode="a")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # 同时返回指定名称的 logger
    named_logger = logging.getLogger(name)
    named_logger.setLevel(level)
    return named_logger

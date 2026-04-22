from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
    model_name: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "deepseek-chat"))


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = float(os.getenv("GENERATION_TEMPERATURE", "0.0"))
    top_p: float = float(os.getenv("GENERATION_TOP_P", "1.0"))
    max_tokens: int = int(os.getenv("GENERATION_MAX_TOKENS", "4096"))
    timeout: int = int(os.getenv("GENERATION_TIMEOUT", "60"))
    max_retry: int = int(os.getenv("GENERATION_MAX_RETRY", "3"))
    optimizer_timeout: int = int(os.getenv("OPTIMIZER_TIMEOUT", "180"))
    optimizer_max_tokens: int = int(os.getenv("OPTIMIZER_MAX_TOKENS", "8192"))


@dataclass(frozen=True)
class IterationConfig:
    max_iteration: int = int(os.getenv("MAX_ITERATION", "10"))
    min_score_improvement: float = float(os.getenv("MIN_SCORE_IMPROVEMENT", "2.0"))
    target_score: float = float(os.getenv("TARGET_SCORE", "95.0"))
    candidate_count: int = int(os.getenv("CANDIDATE_COUNT", "3"))
    beam_search_width: int = int(os.getenv("BEAM_SEARCH_WIDTH", "3"))


@dataclass(frozen=True)
class RollbackConfig:
    """Prompt 回退保护配置：当新候选分数低于全局历史最优时自动回退"""
    enabled: bool = bool(os.getenv("ROLLBACK_ENABLED", "true"))
    tolerance: float = float(os.getenv("ROLLBACK_TOLERANCE", "0.0"))
    # tolerance 含义：新候选分数 >= 全局最优 - tolerance 时仍被接受（容忍微小波动）
    # 例如 tolerance=2.0 表示新分数只比全局最优低2分以内时仍接受，不触发回退
    max_consecutive_rollback: int = int(os.getenv("MAX_CONSECUTIVE_ROLLBACK", "3"))
    # 连续回退次数上限：达到后停止迭代，避免无限回退循环


@dataclass(frozen=True)
class CircuitBreakerConfig:
    consecutive_score_decline_threshold: int = int(os.getenv("CONSECUTIVE_SCORE_DECLINE_THRESHOLD", "2"))
    evaluation_exception_rate_threshold: float = float(os.getenv("EVALUATION_EXCEPTION_RATE_THRESHOLD", "0.10"))
    generation_exception_rate_threshold: float = float(os.getenv("GENERATION_EXCEPTION_RATE_THRESHOLD", "0.15"))


@dataclass(frozen=True)
class CalibrationConfig:
    pearson_threshold: float = float(os.getenv("CALIBRATION_PEARSON_THRESHOLD", "0.85"))
    krippendorff_threshold: float = float(os.getenv("CALIBRATION_KRIPPENDORFF_THRESHOLD", "0.80"))
    random_check_count: int = int(os.getenv("CALIBRATION_RANDOM_CHECK_COUNT", "5"))
    recheck_threshold: float = float(os.getenv("CALIBRATION_RECHECK_THRESHOLD", "0.80"))


@dataclass(frozen=True)
class TrajectoryConfig:
    window_size: int = int(os.getenv("TRAJECTORY_WINDOW_SIZE", "3"))
    best_history_count: int = int(os.getenv("BEST_HISTORY_COUNT", "2"))


@dataclass(frozen=True)
class ResamplingConfig:
    """动态重采样配置：每轮随机划分 train/val"""
    enabled: bool = bool(os.getenv("RESAMPLING_ENABLED", "true"))
    train_ratio: float = float(os.getenv("RESAMPLING_TRAIN_RATIO", "0.75"))  # 9/12
    seed: int = int(os.getenv("RESAMPLING_SEED", "42"))  # 基础种子，每轮 +round_num 实现不同混洗
    stratified: bool = bool(os.getenv("RESAMPLING_STRATIFIED", "true"))  # 按sample_type分层抽样


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    iteration: IterationConfig = field(default_factory=IterationConfig)
    rollback: RollbackConfig = field(default_factory=RollbackConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    resampling: ResamplingConfig = field(default_factory=ResamplingConfig)
    max_concurrency: int = int(os.getenv("MAX_CONCURRENCY", "10"))


# 全局配置单例
settings = AppConfig()

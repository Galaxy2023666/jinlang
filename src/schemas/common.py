from __future__ import annotations

from enum import Enum
from typing import ClassVar, Optional

from pydantic import BaseModel, Field


# ==================== 枚举定义 ====================

class SampleType(str, Enum):
    NORMAL = "normal"
    HARD = "hard"
    BOUNDARY = "boundary"


class ExceptionType(str, Enum):
    API_ERROR = "api_error"
    EMPTY_CONTENT = "empty_content"
    FORMAT_ERROR = "format_error"
    UNKNOWN = "unknown"


class GenerationStatus(str, Enum):
    SUCCESS = "success"
    EXCEPTION = "exception"


class EvaluationStatus(str, Enum):
    SUCCESS = "success"
    EXCEPTION = "exception"


class ErrorType(str, Enum):
    FORMAT = "format"
    LOGIC = "logic"
    FACT = "fact"
    TONE = "tone"
    CONSTRAINT_MISSING = "constraint_missing"
    EXAMPLE_MISLEADING = "example_misleading"
    TASK_MISUNDERSTANDING = "task_misunderstanding"


# ==================== 模块化Prompt结构 ====================

class PromptModules(BaseModel):
    """6模块Prompt结构"""
    role: str = Field(..., description="角色定义")
    task: str = Field(..., description="任务指令")
    constraints: str = Field(..., description="约束规则")
    evaluation: str = Field(..., description="评估标准")
    few_shot: str = Field(..., description="少样本示例")
    format: str = Field(..., description="输出格式")

    # 必需模块（为空则阻断生成）；few_shot 可以为空，由Agent C后续补充
    REQUIRED_MODULES: ClassVar[set[str]] = {"role", "task", "constraints", "evaluation", "format"}

    def validate_completeness(self, required_only: bool = True) -> list[str]:
        """校验模块完整性，返回缺失模块列表。
        required_only=True 时仅检查必需模块（few_shot允许为空）。
        """
        check_fields = self.REQUIRED_MODULES if required_only else set(self.model_fields.keys())
        missing = []
        for field_name in check_fields:
            value = getattr(self, field_name)
            if not value or not value.strip():
                missing.append(field_name)
        return missing

    def build_prompt_text(self) -> str:
        """按照固定模板拼接模块化Prompt"""
        return (
            f"---ROLE---\n{self.role}\n\n"
            f"---TASK---\n{self.task}\n\n"
            f"---CONSTRAINTS---\n{self.constraints}\n\n"
            f"---EVALUATION CRITERIA---\n{self.evaluation}\n\n"
            f"---FEW-SHOT EXAMPLES---\n{self.few_shot}\n\n"
            f"---OUTPUT FORMAT---\n{self.format}"
        )


class PromptVersion(BaseModel):
    """带版本信息的Prompt"""
    version: str = Field(..., description="版本号，如 v1.0, v2.0")
    modules: PromptModules = Field(..., description="6模块内容")

    @property
    def prompt_text(self) -> str:
        return self.modules.build_prompt_text()


# ==================== 输入数据 ====================

class InputData(BaseModel):
    """单条输入数据"""
    input_id: str = Field(..., description="输入数据ID")
    input_content: str = Field(..., description="输入内容")
    sample_type: SampleType = Field(default=SampleType.NORMAL, description="样本类型")
    golden_output: str = Field("", description="黄金标准输出")


class GenerationConfigSchema(BaseModel):
    """生成配置"""
    model_config = {"protected_namespaces": ()}
    model_name: str = "gpt-4o"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    timeout: int = 60
    max_retry: int = 3


# ==================== 评分Rubric ====================

class RubricDimension(BaseModel):
    """评分维度"""
    dimension_name: str = Field(..., description="维度名称")
    weight: float = Field(..., description="权重，所有维度之和应为1.0")
    full_score: int = Field(default=100, description="满分")
    scoring_rules: str = Field(..., description="评分规则描述")


class RubricConfig(BaseModel):
    """评分Rubric配置"""
    dimensions: list[RubricDimension] = Field(..., description="评分维度列表")
    critique_requirements: str = Field(
        default="Critique必须按照指定结构输出，明确错误位点、错误类型、扣分值、优化方向",
        description="Critique要求说明"
    )


# ==================== 结构化Critique（TextGrad 4字段） ====================

class StructuredCritique(BaseModel):
    """TextGrad结构化文本梯度"""
    error_site: str = Field(..., description="错误位点：对应Prompt模块或生成内容具体部分")
    error_type: str = Field(..., description="错误类型：format/logic/fact/tone/constraint_missing/example_misleading")
    deduction_value: float = Field(..., description="梯度大小/扣分值（0-40）")
    error_content: str = Field(..., description="生成内容中的错误片段")
    golden_standard: str = Field(..., description="黄金标准对照片段")
    optimization_direction: str = Field(..., description="可直接落地的修正建议")


# ==================== Agent A (Generator) Schema ====================

class GeneratorInput(BaseModel):
    """Agent A 输入"""
    task_id: str = Field(..., description="任务ID")
    prompt_version: str = Field(..., description="Prompt版本号")
    prompt_content: PromptModules = Field(..., description="6模块Prompt内容")
    input_data: InputData = Field(..., description="输入数据")
    generation_config: GenerationConfigSchema = Field(default_factory=GenerationConfigSchema)


class ExceptionInfo(BaseModel):
    """异常信息"""
    exception_type: str = Field(..., description="异常类型")
    exception_detail: str = Field(..., description="异常详情")
    retry_count: int = Field(default=0, description="重试次数")


class GeneratorOutput(BaseModel):
    """Agent A 输出"""
    model_config = {"protected_namespaces": ()}
    task_id: str
    input_id: str
    prompt_version: str
    generation_status: GenerationStatus
    generation_content: str = ""
    exception_info: Optional[ExceptionInfo] = None
    generation_time: str = ""
    model_info: str = ""


# ==================== Agent B (Evaluator) Schema ====================

class DimensionScore(BaseModel):
    """维度得分"""
    dimension_name: str
    score: float = Field(..., ge=0, le=100)
    full_score: int = 100
    deduction_reason: str = ""


class EvaluatorInput(BaseModel):
    """Agent B 输入"""
    task_id: str
    input_id: str
    prompt_version: str
    task_definition: str
    input_content: str
    golden_output: str
    actual_output: str
    rubric_config: RubricConfig


class EvaluatorOutput(BaseModel):
    """Agent B 输出"""
    task_id: str
    input_id: str
    prompt_version: str
    overall_score: float = Field(default=0.0, ge=0, le=100)
    dimension_scores: list[DimensionScore] = Field(default_factory=list)
    structured_critique: list[StructuredCritique] = Field(default_factory=list)
    evaluation_status: EvaluationStatus = EvaluationStatus.SUCCESS
    exception_info: str = ""
    actual_output: str = ""


# ==================== Agent C (Meta-Optimizer) Schema ====================

class OptimizationStrategy(BaseModel):
    """优化策略"""
    name: str = Field(..., description="策略名称")
    trigger_condition: str = Field(..., description="触发条件")
    execution_logic: str = Field(..., description="执行逻辑")


class TrajectoryEntry(BaseModel):
    """单轮迭代轨迹"""
    version: str
    overall_score: float
    dimension_avg_scores: dict[str, float] = Field(default_factory=dict)
    top3_high_freq_errors: list[str] = Field(default_factory=list)
    critique_summary: str = ""
    iteration_round: int


class TrajectoryMemory(BaseModel):
    """轨迹记忆"""
    recent_trajectory: list[TrajectoryEntry] = Field(default_factory=list)
    best_history_trajectory: list[TrajectoryEntry] = Field(default_factory=list)
    related_experience_trajectory: list[TrajectoryEntry] = Field(default_factory=list)


class WorstCase(BaseModel):
    """最差Case"""
    input_id: str
    actual_output: str
    golden_output: str
    score: float
    critique: list[StructuredCritique] = Field(default_factory=list)


class CurrentIterationInfo(BaseModel):
    """本轮迭代信息"""
    iteration_round: int
    max_iteration: int
    top3_high_freq_errors: list[str] = Field(default_factory=list)
    worst_cases: list[WorstCase] = Field(default_factory=list)
    score_change: float = 0.0


class OptimizationConfig(BaseModel):
    """优化配置"""
    candidate_count: int = 3
    optimization_strategies: list[OptimizationStrategy] = Field(default_factory=list)
    beam_search_width: int = 3
    min_score_improvement: float = 2.0


class OptimizedPromptCandidate(BaseModel):
    """优化后的候选Prompt"""
    candidate_id: str
    optimization_strategy: str
    target_errors: str
    optimized_prompt: PromptModules
    optimization_explanation: str


class OptimizerInput(BaseModel):
    """Agent C 输入"""
    task_definition: str
    current_prompt: PromptVersion
    trajectory_memory: TrajectoryMemory = Field(default_factory=TrajectoryMemory)
    current_iteration_info: CurrentIterationInfo = Field(default_factory=CurrentIterationInfo)
    optimization_config: OptimizationConfig = Field(default_factory=OptimizationConfig)


class OptimizerOutput(BaseModel):
    """Agent C 输出"""
    root_cause_analysis: str = ""
    prompt_candidates: list[OptimizedPromptCandidate] = Field(default_factory=list)


# ==================== 验证集对比结果 ====================

class ValidationItemResult(BaseModel):
    """单条验证数据的对比结果"""
    input_id: str
    sample_type: str = ""
    input_content: str = ""
    golden_output: str = ""
    baseline_output: str = ""
    optimized_output: str = ""
    baseline_score: float = 0.0
    optimized_score: float = 0.0
    score_change: float = 0.0
    baseline_dimension_scores: list[DimensionScore] = Field(default_factory=list)
    optimized_dimension_scores: list[DimensionScore] = Field(default_factory=list)
    generation_exception: str = ""


class ValidationResult(BaseModel):
    """验证集对比总览"""
    task_id: str
    validation_count: int
    baseline_avg_score: float = 0.0
    optimized_avg_score: float = 0.0
    score_improvement: float = 0.0
    improved_count: int = 0
    declined_count: int = 0
    unchanged_count: int = 0
    items: list[ValidationItemResult] = Field(default_factory=list)
    baseline_prompt_version: str = "v1.0"
    optimized_prompt_version: str = ""


# ==================== 迭代结果 ====================

class IterationResult(BaseModel):
    """单轮迭代结果"""
    iteration_round: int
    prompt_version: str
    candidate_scores: dict[str, float] = Field(default_factory=dict)
    candidate_score_variance: dict[str, float] = Field(default_factory=dict)
    candidate_boundary_pass_rate: dict[str, float] = Field(default_factory=dict)
    best_candidate_id: str = ""
    weighted_avg_score: float = 0.0
    all_evaluation_results: list[EvaluatorOutput] = Field(default_factory=list)
    generation_exception_rate: float = 0.0
    evaluation_exception_rate: float = 0.0
    # 动态重采样相关
    train_ids: list[str] = Field(default_factory=list)
    val_ids: list[str] = Field(default_factory=list)
    rolling_val_score: float = 0.0
    rolling_val_details: list[dict] = Field(default_factory=list)


class StopReason(str, Enum):
    MAX_ITERATION = "max_iteration_reached"
    SCORE_PLATEAU = "score_plateau"
    TARGET_REACHED = "target_score_reached"
    ABILITY_DEGRADATION = "ability_degradation"
    NO_SIGNIFICANT_ERRORS = "no_significant_errors"
    CIRCUIT_BREAK = "circuit_break_triggered"


class OptimizationReport(BaseModel):
    """优化报告"""
    total_iterations: int
    stop_reason: StopReason
    best_prompt_version: str
    best_prompt: PromptModules
    best_weighted_avg_score: float
    score_progression: list[float] = Field(default_factory=list)
    iteration_results: list[IterationResult] = Field(default_factory=list)

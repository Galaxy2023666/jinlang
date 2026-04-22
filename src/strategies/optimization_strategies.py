from __future__ import annotations

from src.schemas.common import OptimizationStrategy


# ==================== 8种可配置化优化策略 ====================

def get_default_strategies() -> list[OptimizationStrategy]:
    """获取默认优化策略库"""
    return [
        OptimizationStrategy(
            name="约束增强策略",
            trigger_condition="高频错误为约束缺失类、格式类",
            execution_logic="在Constraints模块补充明确的硬性约束、禁止项、边界处理规则，明确违规后果",
        ),
        OptimizationStrategy(
            name="示例优化策略",
            trigger_condition="高频错误为逻辑类、示例误导类",
            execution_logic="在Few-shot模块补充/替换对应错误场景的示例，包含错误输入、正确输出、错误规避说明",
        ),
        OptimizationStrategy(
            name="角色对齐策略",
            trigger_condition="高频错误为语气类、身份不符类",
            execution_logic="优化Role模块，补充精准的身份定义、专业要求、语气风格，对齐任务目标受众",
        ),
        OptimizationStrategy(
            name="指令重构策略",
            trigger_condition="高频错误为任务理解偏差类",
            execution_logic="重构Task模块，用无歧义语言描述任务，明确输入输出要求，拆分复杂任务为分步指令",
        ),
        OptimizationStrategy(
            name="梯度定向修正策略",
            trigger_condition="连续2轮出现相同高频错误",
            execution_logic="强制针对该错误在对应模块补充专项修正，明确禁止项，优化后做预校验",
        ),
        OptimizationStrategy(
            name="结构标准化策略",
            trigger_condition="错误为输出格式混乱、模块缺失",
            execution_logic="优化Format模块，补充严格的JSON Schema，明确必填字段、类型，增加格式校验说明",
        ),
        OptimizationStrategy(
            name="评估标准对齐策略",
            trigger_condition="错误为不符合评估要求",
            execution_logic="优化Evaluation模块，让生成器提前明确评估标准，主动对齐要求",
        ),
        OptimizationStrategy(
            name="最小化修改策略",
            trigger_condition="上一轮分数提升<2分，或出现能力退化",
            execution_logic="仅修改Top1优先级的错误模块，其他模块完全保留，避免整段改写导致的能力丢失",
        ),
    ]


def get_strategies_text() -> str:
    """获取策略库文本描述（用于Agent C的Prompt）"""
    strategies = get_default_strategies()
    lines = []
    for s in strategies:
        lines.append(f"- {s.name}：{s.trigger_condition} → {s.execution_logic}")
    return "\n".join(lines)


def select_strategies_for_errors(
    error_types: list[str],
    score_change: float,
    consecutive_same_errors: int = 0,
) -> list[str]:
    """
    根据错误类型和迭代状态，自动推荐应使用的策略。

    Args:
        error_types: 高频错误类型列表
        score_change: 相比上轮的分数变化
        consecutive_same_errors: 连续出现相同错误的轮数

    Returns:
        推荐策略名称列表
    """
    recommended = set()
    all_strategies = get_default_strategies()
    strategy_map = {s.name: s for s in all_strategies}

    # 基于错误类型匹配策略
    error_to_strategy = {
        "constraint_missing": "约束增强策略",
        "format": ["约束增强策略", "结构标准化策略"],
        "logic": "示例优化策略",
        "example_misleading": "示例优化策略",
        "tone": "角色对齐策略",
        "task_misunderstanding": "指令重构策略",
        "fact": "示例优化策略",
    }

    for error_type in error_types:
        strategies_for_error = error_to_strategy.get(error_type, [])
        if isinstance(strategies_for_error, str):
            strategies_for_error = [strategies_for_error]
        recommended.update(strategies_for_error)

    # 连续2轮相同错误 → 梯度定向修正
    if consecutive_same_errors >= 2:
        recommended.add("梯度定向修正策略")

    # 分数提升<2分或退化 → 最小化修改
    if score_change < 2.0:
        recommended.add("最小化修改策略")

    # 确保至少返回一个策略
    if not recommended:
        recommended.add("约束增强策略")

    return list(recommended)

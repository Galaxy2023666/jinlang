from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from src.schemas.common import (
    EvaluatorInput,
    GeneratorInput,
    OptimizerInput,
)
from src.strategies.optimization_strategies import select_strategies_for_errors

logger = logging.getLogger(__name__)

# 财报数据文件路径（相对于项目根目录）
_FINANCIAL_DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "samples", "company_financial_data.json"
)

# 缓存已加载的财报数据
_financial_data_cache: dict | None = None


def _load_financial_data() -> dict:
    """加载预搜索的财报数据（带缓存）"""
    global _financial_data_cache
    if _financial_data_cache is not None:
        return _financial_data_cache
    try:
        with open(_FINANCIAL_DATA_PATH, "r", encoding="utf-8") as f:
            _financial_data_cache = json.load(f)
        logger.info(f"已加载财报数据文件: {_FINANCIAL_DATA_PATH}")
    except FileNotFoundError:
        logger.warning(f"财报数据文件不存在: {_FINANCIAL_DATA_PATH}")
        _financial_data_cache = {}
    except json.JSONDecodeError as e:
        logger.error(f"财报数据文件JSON解析失败: {e}")
        _financial_data_cache = {}
    return _financial_data_cache


def _find_matching_company(input_content: str, financial_data: dict) -> dict | None:
    """根据输入内容匹配对应的财报数据条目。

    依次尝试用股票代码、公司全称、简称进行匹配。
    """
    for key, data in financial_data.items():
        if key.startswith("_"):
            continue
        # 尝试股票代码匹配
        stock_code = data.get("股票代码", "")
        if stock_code and stock_code in input_content:
            return data
        # 尝试公司全称匹配
        company_name = data.get("公司名称", "")
        if company_name and company_name in input_content:
            return data
    return None


def _format_financial_context(company_data: dict) -> str:
    """将单个公司的财报数据格式化为可注入prompt的文本。"""
    lines = []
    lines.append(f"【预搜索财报数据 - {company_data['公司名称']}（{company_data['股票代码']}）】")
    industry = company_data.get("行业", "未知")
    lines.append(f"所属行业：{industry}")

    # 行业均值参考（若数据文件提供）
    financial_data = _load_financial_data()
    industry_ref_map = financial_data.get("_行业平均参考", {}) if isinstance(financial_data, dict) else {}
    if industry and industry in industry_ref_map:
        ref = industry_ref_map.get(industry, {})
        if isinstance(ref, dict) and ref:
            ref_items = [f"{k}{v}" for k, v in ref.items()]
            lines.append(f"行业平均参考（区间/常见水平）：{'；'.join(ref_items)}")

    def _append_year_block(year_key: str) -> None:
        year_data = company_data.get(year_key)
        if not isinstance(year_data, dict) or not year_data:
            return

        lines.append(f"\n{year_key}主要财务指标（单位：亿元；比率为%或倍数；周转天数为天）：")
        items: list[str] = []

        def add_money(field: str, label: str) -> None:
            if field not in year_data:
                return
            val = year_data[field]
            if isinstance(val, (int, float)):
                items.append(f"{label}{val:.2f}亿元")

        def add_money_signed_profit(field: str, label: str) -> None:
            if field not in year_data:
                return
            val = year_data[field]
            if isinstance(val, (int, float)):
                items.append(f"{label}{'亏损' if val < 0 else ''}{abs(val):.2f}亿元")

        def add_percent(field: str, label: str) -> None:
            if field not in year_data:
                return
            val = year_data[field]
            if isinstance(val, (int, float)):
                items.append(f"{label}{val:.2f}%")

        def add_ratio(field: str, label: str) -> None:
            if field not in year_data:
                return
            val = year_data[field]
            if isinstance(val, (int, float)):
                items.append(f"{label}{val:.2f}")

        def add_days(field: str, label: str) -> None:
            if field not in year_data:
                return
            val = year_data[field]
            if isinstance(val, (int, float)):
                items.append(f"{label}{int(val)}天")

        def add_turnover(field: str, label: str) -> None:
            if field not in year_data:
                return
            val = year_data[field]
            if isinstance(val, (int, float)):
                items.append(f"{label}{val:.2f}次")

        # 规模与盈利
        add_money("营业收入", "营业收入")
        add_money_signed_profit("归母净利润", "归母净利润")
        add_money_signed_profit("扣非净利润", "扣非净利润")

        # 偿债与结构
        add_percent("资产负债率", "资产负债率")
        add_ratio("流动比率", "流动比率")
        add_ratio("速动比率", "速动比率")

        # 现金流与盈利质量
        if "经营活动现金流净额" in year_data and isinstance(year_data["经营活动现金流净额"], (int, float)):
            val = float(year_data["经营活动现金流净额"])
            items.append(f"经营活动现金流净额{'流出' if val < 0 else ''}{abs(val):.2f}亿元")

        # 盈利能力
        add_percent("毛利率", "毛利率")
        add_percent("ROE", "ROE(净资产收益率)")

        # 营运效率（如有）
        add_days("存货周转天数", "存货周转天数")
        add_days("应收账款周转天数", "应收账款周转天数")
        add_turnover("总资产周转率", "总资产周转率")

        if items:
            lines.append("；".join(items))

    for year_key in ["2022年", "2023年", "2024年", "2025Q1"]:
        _append_year_block(year_key)

    return "\n".join(lines)


# ==================== Agent A (Generator) System Prompt ====================

GENERATOR_SYSTEM_PROMPT = """你是一个严格按照指令执行任务的AI助手。请严格基于给定的角色、任务、约束和格式要求生成输出。"""


def build_generator_user_prompt(input_data: GeneratorInput) -> str:
    """构建Agent A的用户Prompt，自动注入预搜索的财报数据上下文。"""
    prompt_text = input_data.prompt_content.build_prompt_text()
    input_content = input_data.input_data.input_content

    # 尝试匹配预搜索财报数据
    financial_data = _load_financial_data()
    company_data = _find_matching_company(input_content, financial_data)
    financial_context = ""
    if company_data:
        financial_context = _format_financial_context(company_data)
        logger.info(f"已匹配到财报数据: {company_data.get('公司名称', '未知')}")

    if financial_context:
        return (
            f"{prompt_text}\n\n"
            f"{financial_context}\n\n"
            f"请严格基于以上预搜索财报数据进行分析（引用具体数值支撑结论），处理以下输入：\n{input_content}"
        )
    else:
        return f"{prompt_text}\n\n请处理以下输入：\n{input_content}"


# ==================== Agent B (Evaluator) System Prompt ====================

EVALUATOR_SYSTEM_PROMPT = """你是一名铁面无私、绝对客观的任务质量评估专家，核心职责是严格按照给定的评分规则，对AI生成的实际输出进行多维度打分，并输出结构化的缺陷分析。

---核心规则---
1. 绝对客观：只基于实际输出、黄金输出、评分规则判断，不得加入主观偏好，不得放宽标准
2. 严格对标：所有打分和批评必须对比实际输出和黄金输出，每个扣分项必须对应具体的内容片段
3. 格式强制：必须严格输出JSON格式，不得添加任何JSON外的解释性文本、markdown格式、前后缀内容
4. 结构化要求：Critique必须按照指定结构输出，明确错误位点、错误类型、扣分值、优化方向

---数据源差异容忍规则（极其重要）---
生成器（Agent A）是基于系统预搜索的公开财报数据进行分析的（通常包含2022-2024年年报及2025年一季报关键指标、部分营运效率指标、以及行业平均参考区间），因此生成内容中引用的财务数据可能与黄金输出中的预设参考值存在合理数值差异。
- 数据源差异示例：生成输出引用"净利润1.54亿元" vs 黄金输出预设"1.77亿元" → 这是不同数据口径的正常差异，不应判为数据错误
- 趋势方向一致但数值不同：如生成输出"净利润下降"且有数据支撑，即使黄金输出中该值为"小幅增长" → 趋势差异属于数据口径不同，不应视为关键错误
- 真正的错误仅限：①凭空编造的虚假数据（明显不合理的数值如利润率999%）②使用占位符代替真实数据（如"XX亿元"）③结论与自身引用数据自相矛盾
- 评估时，对于"数据源差异"类型的数值偏差，应在constraint_missing中标注（"未对齐黄金输出的数据口径"），而非在fact中标注（fact仅限编造/虚构）

---错误类型(error_type)严格定义---
- fact：仅限编造/虚构/捏造财务数据、使用占位符代替真实数据、凭空捏造经营情况。每条扣分值上限20分。
- constraint_missing：遗漏黄金输出中包含的分析维度、未覆盖关键指标、未遵循用户指定的分析深度/范围、数据口径差异（与黄金输出引用数据源不同导致的数值偏差）。每条扣分值上限15分。
- logic：分析链条断裂（指标与结论矛盾）、推理过程错误、因果倒置。每条扣分值上限15分。
- format：输出格式不符合要求、结构混乱。每条扣分值上限10分。
- tone：语气不符合角色定位、表述不够专业或过于随意。每条扣分值上限10分。
- example_misleading：Few-shot示例与实际任务场景不符导致误导。每条扣分值上限15分。

---扣分纪律---
- 单条critique的deduction_value不得超过该error_type的上限
- 同一error_type的累计扣分不得超过该维度总分的50%
- 维度得分 = 满分 - 所有相关critique的deduction_value之和，最低为0"""


def build_evaluator_user_prompt(input_data: EvaluatorInput) -> str:
    """构建Agent B的用户Prompt"""
    rubric_text = _build_rubric_text(input_data.rubric_config)
    return f"""---任务定义---
{input_data.task_definition}

---评分规则(Rubric)---
{rubric_text}

---输入内容---
{input_data.input_content}

---理想态黄金输出---
{input_data.golden_output}

---实际生成输出---
{input_data.actual_output}

---输出JSON Schema（严格遵守，不得新增/删减字段）---
{{
  "task_id": "{input_data.task_id}",
  "input_id": "{input_data.input_id}",
  "prompt_version": "{input_data.prompt_version}",
  "overall_score": number (0-100),
  "dimension_scores": [
    {{
      "dimension_name": "string",
      "score": number (0-full_score),
      "full_score": number,
      "deduction_reason": "string"
    }}
  ],
  "structured_critique": [
    {{
      "error_site": "string（对应Prompt的6模块或生成内容具体位置）",
      "error_type": "string（严格从以下选择：fact/constraint_missing/logic/format/tone/example_misleading。注意：数据源差异导致的数值偏差归入constraint_missing而非fact）",
      "deduction_value": number (0-20, fact上限20, constraint_missing上限15, logic上限15, format上限10, tone上限10, example_misleading上限15),
      "error_content": "string（生成内容中的错误片段）",
      "golden_standard": "string（黄金标准对照片段）",
      "optimization_direction": "string（可直接落地的修正建议）"
    }}
  ],
  "evaluation_status": "success",
  "exception_info": ""
}}"""


def _build_rubric_text(rubric_config) -> str:
    """将RubricConfig转换为文本"""
    lines = []
    for dim in rubric_config.dimensions:
        lines.append(
            f"- {dim.dimension_name}（权重{dim.weight}，满分{dim.full_score}分）：{dim.scoring_rules}"
        )
    return "\n".join(lines)


def build_evaluator_user_prompt_no_golden(input_data: EvaluatorInput) -> str:
    """构建无黄金输出的评估Prompt，用于 Golden Output 合规性审计。

    与 build_evaluator_user_prompt 完全一致，唯一区别：
    - 移除「理想态黄金输出」字段
    - structured_critique 中 golden_standard 改为 rubric_rule_reference（引用评分规则而非黄金输出）
    - 增加「审计模式」说明，要求 LLM 纯粹基于 Rubric 独立打分
    """
    rubric_text = _build_rubric_text(input_data.rubric_config)
    return f"""---任务定义---
{input_data.task_definition}

---评分规则(Rubric)---
{rubric_text}

---输入内容---
{input_data.input_content}

---待评估输出---
{input_data.actual_output}

---审计模式说明---
本次评估为合规性审计模式，不提供理想态黄金输出作为参考。
请严格基于评分规则(Rubric)独立评估待评估输出的质量。
- 每个扣分项必须对应评分规则中的具体条款
- structured_critique 中的 golden_standard 字段请填写对应的评分规则原文（而非黄金输出片段）

---输出JSON Schema（严格遵守，不得新增/删减字段）---
{{
  "task_id": "{input_data.task_id}",
  "input_id": "{input_data.input_id}",
  "prompt_version": "{input_data.prompt_version}",
  "overall_score": number (0-100),
  "dimension_scores": [
    {{
      "dimension_name": "string",
      "score": number (0-full_score),
      "full_score": number,
      "deduction_reason": "string"
    }}
  ],
  "structured_critique": [
    {{
      "error_site": "string（对应生成内容具体位置）",
      "error_type": "string（严格从以下选择：fact/constraint_missing/logic/format/tone/example_misleading）",
      "deduction_value": number (0-20, fact上限20, constraint_missing上限15, logic上限15, format上限10, tone上限10, example_misleading上限15),
      "error_content": "string（待评估输出中的不足片段）",
      "golden_standard": "string（此处填写对应的评分规则原文要求）",
      "optimization_direction": "string（可直接落地的修正建议）"
    }}
  ],
  "evaluation_status": "success",
  "exception_info": ""
}}"""


# ==================== Agent C (Meta-Optimizer) System Prompt ====================

OPTIMIZER_SYSTEM_PROMPT = """你是全球顶级的提示词工程专家与大模型优化专家，核心职责是基于结构化评估结果和历史迭代轨迹，对Prompt进行模块化优化，生成更高质量的Prompt候选集，持续提升任务执行效果。

---核心规则---
1. 根因优先：必须先基于结构化Critique完成错误根因分析，明确问题模块、问题本质、优化优先级，再进行修改
2. 模块化修改：严格按照Prompt的6个固定模块修改，仅修改有问题的模块，无问题模块必须完全保留，禁止整段无差别改写
3. 梯度定向优化：优先解决扣分值最高的Top3高频错误，每个优化动作必须对应明确的错误点，禁止无意义的措辞修改
4. 多样性保证：3个候选Prompt必须采用不同的优化策略组合，修改不同的模块，避免同质化
5. 可追溯性：每个候选必须附带明确的优化说明，标注修改的模块、使用的策略、针对的错误、预期效果"""


def build_optimizer_user_prompt(input_data: OptimizerInput) -> str:
    """构建Agent C的用户Prompt"""
    current_prompt_text = f"版本: {input_data.current_prompt.version}\n"
    current_prompt_text += f"总分: {getattr(input_data.current_prompt, 'overall_score', 'N/A')}\n"
    for field_name in ["role", "task", "constraints", "evaluation", "few_shot", "format"]:
        current_prompt_text += f"\n[{field_name.upper()}]:\n{getattr(input_data.current_prompt.modules, field_name)}"

    trajectory_text = _build_trajectory_text(input_data.trajectory_memory)
    iteration_text = _build_iteration_text(input_data.current_iteration_info)

    # 根据当前高频错误筛选推荐策略，而非全量传入
    strategies_text = _build_recommended_strategies_text(
        input_data.current_iteration_info, input_data.optimization_config
    )

    return f"""---任务核心定义---
{input_data.task_definition}

---当前Prompt版本信息---
{current_prompt_text}

---历史迭代轨迹记忆---
{trajectory_text}

---本轮迭代核心信息---
{iteration_text}

---推荐优化策略（基于当前错误自动筛选）---
{strategies_text}

---输出要求---
严格输出JSON格式，包含3个候选Prompt，不得添加任何JSON外的内容。

---输出JSON Schema---
{{
  "root_cause_analysis": "string（完整的错误根因分析）",
  "prompt_candidates": [
    {{
      "candidate_id": "string（如 candidate_1）",
      "optimization_strategy": "string（使用的策略名称）",
      "target_errors": "string（针对的错误列表）",
      "optimized_prompt": {{
        "role": "string",
        "task": "string",
        "constraints": "string",
        "evaluation": "string",
        "few_shot": "string",
        "format": "string"
      }},
      "optimization_explanation": "string（详细的优化说明）"
    }}
  ]
}}"""


def _build_trajectory_text(memory) -> str:
    """将轨迹记忆转为文本"""
    sections = []

    if memory.recent_trajectory:
        lines = []
        for entry in memory.recent_trajectory:
            lines.append(f"版本 {entry.version}（第{entry.iteration_round}轮）：总分 {entry.overall_score}，"
                         f"高频错误: {', '.join(entry.top3_high_freq_errors[:3])}")
        sections.append("最近轨迹:\n" + "\n".join(lines))

    if memory.best_history_trajectory:
        lines = []
        for entry in memory.best_history_trajectory:
            lines.append(f"版本 {entry.version}：总分 {entry.overall_score}")
        sections.append("历史最佳:\n" + "\n".join(lines))

    return "\n\n".join(sections) if sections else "（暂无历史轨迹）"


def _build_iteration_text(info) -> str:
    """将迭代信息转为文本"""
    lines = [
        f"当前轮次: {info.iteration_round}/{info.max_iteration}",
        f"分数变化: {info.score_change:+.1f}",
    ]
    if info.top3_high_freq_errors:
        lines.append(f"Top3高频错误: {', '.join(info.top3_high_freq_errors[:3])}")
    if info.worst_cases:
        worst_lines = []
        for i, case in enumerate(info.worst_cases[:3]):
            worst_lines.append(f"  Case {i+1}（得分{case.score}）: 输入={case.input_id[:50]}...")
        lines.append("最差Case:\n" + "\n".join(worst_lines))
    return "\n".join(lines)


def _build_recommended_strategies_text(iteration_info, optimization_config) -> str:
    """根据当前迭代状态筛选推荐策略，而非全量传入，减少prompt长度"""
    if not optimization_config or not optimization_config.optimization_strategies:
        return "（使用默认策略库）"

    # 从高频错误中提取错误类型
    error_types = []
    if iteration_info.top3_high_freq_errors:
        for err_str in iteration_info.top3_high_freq_errors:
            # 格式如 "format(权重15.0)" 或 "constraint_missing(权重20.0)"
            err_type = err_str.split("(")[0].strip() if "(" in err_str else err_str.strip()
            error_types.append(err_type)

    # 根据错误类型筛选推荐策略
    recommended_names = select_strategies_for_errors(
        error_types=error_types,
        score_change=iteration_info.score_change,
    )

    strategy_map = {s.name: s for s in optimization_config.optimization_strategies}
    lines = []
    for name in recommended_names:
        if name in strategy_map:
            s = strategy_map[name]
            lines.append(f"- {s.name}：{s.trigger_condition} → {s.execution_logic}")

    # 如果没有匹配到任何策略，回退到全量
    if not lines:
        return _build_strategies_text(optimization_config)

    return "\n".join(lines)


def _build_strategies_text(config) -> str:
    """将全量优化策略转为文本（仅作后备）"""
    if not config.optimization_strategies:
        return "（使用默认策略库）"
    lines = []
    for strategy in config.optimization_strategies:
        lines.append(f"- {strategy.name}：{strategy.trigger_condition} → {strategy.execution_logic}")
    return "\n".join(lines)

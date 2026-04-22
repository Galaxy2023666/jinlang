from __future__ import annotations

import asyncio
import logging

from src.schemas.common import (
    DimensionScore,
    EvaluationStatus,
    EvaluatorInput,
    EvaluatorOutput,
    StructuredCritique,
)
from src.utils.llm_client import AsyncLLMClient, LLMClient, LLMError, extract_json
from src.utils.prompt_builder import EVALUATOR_SYSTEM_PROMPT, build_evaluator_user_prompt, build_evaluator_user_prompt_no_golden

logger = logging.getLogger(__name__)


class EvaluatorAgent:
    """
    Agent B: The Evaluator（评估器）

    核心职责：与人类判断高度对齐的、可复现的多维度质量评估系统。
    - 评估前校验（空输出直接0分）
    - 多维度打分 + TextGrad结构化Critique
    - JSON格式强制校验 + 自动修复
    - 加权总分计算
    """

    def __init__(self, llm_client: LLMClient, async_llm_client: AsyncLLMClient | None = None):
        self.llm = llm_client
        self.async_llm = async_llm_client

    def evaluate(self, input_data: EvaluatorInput) -> EvaluatorOutput:
        """执行单次评估"""
        # 1. 评估前校验：实际输出为空/异常
        if not input_data.actual_output or not input_data.actual_output.strip():
            logger.warning(f"实际输出为空，直接给0分: input_id={input_data.input_id}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                overall_score=0.0,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info="实际输出为空，无法评估",
                actual_output=input_data.actual_output or "",
                dimension_scores=self._build_zero_dimension_scores(input_data),
                structured_critique=[StructuredCritique(
                    error_site="整体输出",
                    error_type="empty_content",
                    deduction_value=100.0,
                    error_content="(空)",
                    golden_standard=input_data.golden_output[:200] if input_data.golden_output else "(无黄金输出)",
                    optimization_direction="检查生成器配置和Prompt，确保能正常生成内容",
                )],
            )

        # 2. 构建评估Prompt
        user_prompt = build_evaluator_user_prompt(input_data)

        # 3. 调用LLM评估
        try:
            raw_content = self.llm.call(
                system_prompt=EVALUATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=4096,
                max_retry=2,
            )
        except LLMError as e:
            logger.error(f"评估调用失败: {e}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info=f"评估LLM调用失败: {e}",
                actual_output=input_data.actual_output or "",
            )

        # 4. 解析评估结果
        parsed = extract_json(raw_content)
        if parsed is None:
            # JSON格式有误，尝试自动修复
            logger.warning(f"评估输出JSON解析失败，尝试修复...")
            try:
                parsed = self.llm.call_json(
                    system_prompt="你是JSON格式修复专家，仅输出修复后的合法JSON。",
                    user_prompt=f"以下内容应输出纯JSON但格式有误，请修复为合法JSON：\n{raw_content}",
                    temperature=0.0,
                    max_retry=1,
                )
            except LLMError as e:
                logger.error(f"评估JSON修复失败: {e}")
                return EvaluatorOutput(
                    task_id=input_data.task_id,
                    input_id=input_data.input_id,
                    prompt_version=input_data.prompt_version,
                    evaluation_status=EvaluationStatus.EXCEPTION,
                    exception_info=f"评估JSON解析和修复均失败: {e}",
                    actual_output=input_data.actual_output or "",
                )

        # 5. 构建结构化输出
        try:
            overall_score = float(parsed.get("overall_score", 0))
            dimension_scores = []
            for ds in parsed.get("dimension_scores", []):
                dimension_scores.append(DimensionScore(
                    dimension_name=ds.get("dimension_name", ""),
                    score=float(ds.get("score", 0)),
                    full_score=int(ds.get("full_score", 100)),
                    deduction_reason=ds.get("deduction_reason", ""),
                ))

            structured_critique = []
            for sc in parsed.get("structured_critique", []):
                structured_critique.append(StructuredCritique(
                    error_site=sc.get("error_site", ""),
                    error_type=sc.get("error_type", ""),
                    deduction_value=float(sc.get("deduction_value", 0)),
                    error_content=sc.get("error_content", ""),
                    golden_standard=sc.get("golden_standard", ""),
                    optimization_direction=sc.get("optimization_direction", ""),
                ))

            # 计算加权总分（基于rubric维度权重）
            weighted_score = self._calculate_weighted_score(
                dimension_scores, input_data.rubric_config
            )

            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                overall_score=weighted_score if weighted_score > 0 else overall_score,
                dimension_scores=dimension_scores,
                structured_critique=structured_critique,
                evaluation_status=EvaluationStatus.SUCCESS,
                actual_output=input_data.actual_output or "",
            )

        except (ValueError, KeyError, TypeError) as e:
            logger.error(f"评估结果解析异常: {e}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info=f"评估结果解析异常: {e}",
                actual_output=input_data.actual_output or "",
            )

    def batch_evaluate(self, inputs: list[EvaluatorInput]) -> list[EvaluatorOutput]:
        """批量评估"""
        results = []
        for inp in inputs:
            results.append(self.evaluate(inp))
        return results

    async def async_evaluate(self, input_data: EvaluatorInput) -> EvaluatorOutput:
        """异步执行单次评估（与 evaluate 逻辑完全一致）"""

        if not input_data.actual_output or not input_data.actual_output.strip():
            logger.warning(f"实际输出为空，直接给0分: input_id={input_data.input_id}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                overall_score=0.0,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info="实际输出为空，无法评估",
                actual_output=input_data.actual_output or "",
                dimension_scores=self._build_zero_dimension_scores(input_data),
                structured_critique=[StructuredCritique(
                    error_site="整体输出",
                    error_type="empty_content",
                    deduction_value=100.0,
                    error_content="(空)",
                    golden_standard=input_data.golden_output[:200] if input_data.golden_output else "(无黄金输出)",
                    optimization_direction="检查生成器配置和Prompt，确保能正常生成内容",
                )],
            )

        user_prompt = build_evaluator_user_prompt(input_data)

        try:
            raw_content = await self.async_llm.call(
                system_prompt=EVALUATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=4096,
                max_retry=2,
            )
        except LLMError as e:
            logger.error(f"[Async] 评估调用失败: {e}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info=f"评估LLM调用失败: {e}",
                actual_output=input_data.actual_output or "",
            )

        parsed = extract_json(raw_content)
        if parsed is None:
            logger.warning(f"[Async] 评估输出JSON解析失败，尝试修复...")
            try:
                parsed = await self.async_llm.call_json(
                    system_prompt="你是JSON格式修复专家，仅输出修复后的合法JSON。",
                    user_prompt=f"以下内容应输出纯JSON但格式有误，请修复为合法JSON：\n{raw_content}",
                    temperature=0.0,
                    max_retry=1,
                )
            except LLMError as e:
                logger.error(f"[Async] 评估JSON修复失败: {e}")
                return EvaluatorOutput(
                    task_id=input_data.task_id,
                    input_id=input_data.input_id,
                    prompt_version=input_data.prompt_version,
                    evaluation_status=EvaluationStatus.EXCEPTION,
                    exception_info=f"评估JSON解析和修复均失败: {e}",
                    actual_output=input_data.actual_output or "",
                )

        try:
            overall_score = float(parsed.get("overall_score", 0))
            dimension_scores = []
            for ds in parsed.get("dimension_scores", []):
                dimension_scores.append(DimensionScore(
                    dimension_name=ds.get("dimension_name", ""),
                    score=float(ds.get("score", 0)),
                    full_score=int(ds.get("full_score", 100)),
                    deduction_reason=ds.get("deduction_reason", ""),
                ))

            structured_critique = []
            for sc in parsed.get("structured_critique", []):
                structured_critique.append(StructuredCritique(
                    error_site=sc.get("error_site", ""),
                    error_type=sc.get("error_type", ""),
                    deduction_value=float(sc.get("deduction_value", 0)),
                    error_content=sc.get("error_content", ""),
                    golden_standard=sc.get("golden_standard", ""),
                    optimization_direction=sc.get("optimization_direction", ""),
                ))

            weighted_score = self._calculate_weighted_score(
                dimension_scores, input_data.rubric_config
            )

            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                overall_score=weighted_score if weighted_score > 0 else overall_score,
                dimension_scores=dimension_scores,
                structured_critique=structured_critique,
                evaluation_status=EvaluationStatus.SUCCESS,
                actual_output=input_data.actual_output or "",
            )

        except (ValueError, KeyError, TypeError) as e:
            logger.error(f"[Async] 评估结果解析异常: {e}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info=f"评估结果解析异常: {e}",
                actual_output=input_data.actual_output or "",
            )

    async def async_batch_evaluate(self, inputs: list[EvaluatorInput]) -> list[EvaluatorOutput]:
        """异步批量评估（所有输入并行处理）"""
        tasks = [self.async_evaluate(inp) for inp in inputs]
        return list(await asyncio.gather(*tasks))

    def evaluate_no_golden(self, input_data: EvaluatorInput) -> EvaluatorOutput:
        """无黄金输出的独立评估（用于 Golden Output 合规性审计）。

        评价链路与 evaluate() 完全一致：
        - 相同的 EVALUATOR_SYSTEM_PROMPT（人设、错误类型定义、扣分纪律）
        - 相同的 JSON Schema（dimension_scores、structured_critique）
        - 相同的解析逻辑 + JSON 自动修复
        - 相同的 _calculate_weighted_score 加权计算

        唯一区别：user prompt 不包含「理想态黄金输出」，
        LLM 纯粹基于 Rubric 评分规则独立打分。
        """
        # 1. 评估前校验
        if not input_data.actual_output or not input_data.actual_output.strip():
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                overall_score=0.0,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info="实际输出为空，无法评估",
                actual_output=input_data.actual_output or "",
                dimension_scores=self._build_zero_dimension_scores(input_data),
                structured_critique=[StructuredCritique(
                    error_site="整体输出",
                    error_type="empty_content",
                    deduction_value=100.0,
                    error_content="(空)",
                    golden_standard="(无内容，无法评估)",
                    optimization_direction="检查输出内容是否正确生成",
                )],
            )

        # 2. 构建审计用 Prompt（无黄金输出）
        user_prompt = build_evaluator_user_prompt_no_golden(input_data)

        # 3-5. 以下与 evaluate() 完全一致
        try:
            raw_content = self.llm.call(
                system_prompt=EVALUATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=4096,
                max_retry=2,
            )
        except LLMError as e:
            logger.error(f"审计评估调用失败: {e}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info=f"审计评估LLM调用失败: {e}",
                actual_output=input_data.actual_output or "",
            )

        parsed = extract_json(raw_content)
        if parsed is None:
            logger.warning(f"审计评估输出JSON解析失败，尝试修复...")
            try:
                parsed = self.llm.call_json(
                    system_prompt="你是JSON格式修复专家，仅输出修复后的合法JSON。",
                    user_prompt=f"以下内容应输出纯JSON但格式有误，请修复为合法JSON：\n{raw_content}",
                    temperature=0.0,
                    max_retry=1,
                )
            except LLMError as e:
                logger.error(f"审计评估JSON修复失败: {e}")
                return EvaluatorOutput(
                    task_id=input_data.task_id,
                    input_id=input_data.input_id,
                    prompt_version=input_data.prompt_version,
                    evaluation_status=EvaluationStatus.EXCEPTION,
                    exception_info=f"审计评估JSON解析和修复均失败: {e}",
                    actual_output=input_data.actual_output or "",
                )

        try:
            overall_score = float(parsed.get("overall_score", 0))
            dimension_scores = []
            for ds in parsed.get("dimension_scores", []):
                dimension_scores.append(DimensionScore(
                    dimension_name=ds.get("dimension_name", ""),
                    score=float(ds.get("score", 0)),
                    full_score=int(ds.get("full_score", 100)),
                    deduction_reason=ds.get("deduction_reason", ""),
                ))

            structured_critique = []
            for sc in parsed.get("structured_critique", []):
                structured_critique.append(StructuredCritique(
                    error_site=sc.get("error_site", ""),
                    error_type=sc.get("error_type", ""),
                    deduction_value=float(sc.get("deduction_value", 0)),
                    error_content=sc.get("error_content", ""),
                    golden_standard=sc.get("golden_standard", ""),
                    optimization_direction=sc.get("optimization_direction", ""),
                ))

            weighted_score = self._calculate_weighted_score(
                dimension_scores, input_data.rubric_config
            )

            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                overall_score=weighted_score if weighted_score > 0 else overall_score,
                dimension_scores=dimension_scores,
                structured_critique=structured_critique,
                evaluation_status=EvaluationStatus.SUCCESS,
                actual_output=input_data.actual_output or "",
            )

        except (ValueError, KeyError, TypeError) as e:
            logger.error(f"审计评估结果解析异常: {e}")
            return EvaluatorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_id,
                prompt_version=input_data.prompt_version,
                evaluation_status=EvaluationStatus.EXCEPTION,
                exception_info=f"审计评估结果解析异常: {e}",
                actual_output=input_data.actual_output or "",
            )

    def _calculate_weighted_score(
        self,
        dimension_scores: list[DimensionScore],
        rubric_config,
    ) -> float:
        """基于Rubric维度权重计算加权总分"""
        if not dimension_scores or not rubric_config or not rubric_config.dimensions:
            return 0.0

        total_weight = 0.0
        weighted_sum = 0.0

        # 建立维度名称到权重的映射
        weight_map = {d.dimension_name: d.weight for d in rubric_config.dimensions}
        score_map = {d.dimension_name: d.score for d in dimension_scores}

        for dim_name, weight in weight_map.items():
            if dim_name in score_map:
                weighted_sum += score_map[dim_name] * weight
                total_weight += weight

        if total_weight == 0:
            return 0.0

        return round(weighted_sum / total_weight, 2)

    def _build_zero_dimension_scores(self, input_data: EvaluatorInput) -> list[DimensionScore]:
        """构建全零维度分数"""
        scores = []
        if input_data.rubric_config and input_data.rubric_config.dimensions:
            for dim in input_data.rubric_config.dimensions:
                scores.append(DimensionScore(
                    dimension_name=dim.dimension_name,
                    score=0.0,
                    full_score=dim.full_score,
                    deduction_reason="实际输出为空",
                ))
        return scores

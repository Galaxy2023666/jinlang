from __future__ import annotations

import logging
from datetime import datetime

from src.schemas.common import (
    OptimizedPromptCandidate,
    OptimizerInput,
    OptimizerOutput,
    PromptModules,
)
from src.utils.llm_client import LLMClient, LLMError, extract_json
from src.utils.prompt_builder import OPTIMIZER_SYSTEM_PROMPT, build_optimizer_user_prompt
from src.config.settings import settings

logger = logging.getLogger(__name__)


class OptimizerAgent:
    """
    Agent C: The Meta-Optimizer（元优化器）

    核心职责：基于结构化文本梯度和历史轨迹，实现Prompt模块化优化。
    - 错误根因诊断（强制第一步）
    - 束搜索 + 候选集生成（3个候选）
    - 多样性约束与预筛选
    - 基于优化策略库定向修改
    """

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def optimize(self, input_data: OptimizerInput) -> OptimizerOutput:
        """执行单次优化，生成候选Prompt集"""
        # 1. 构建优化Prompt
        user_prompt = build_optimizer_user_prompt(input_data)
        prompt_len = len(OPTIMIZER_SYSTEM_PROMPT) + len(user_prompt)
        logger.info(f"Agent C prompt 总长度: {prompt_len} 字符")

        # 2. 调用LLM生成候选（使用更长的超时和更大的max_tokens）
        try:
            raw_content = self.llm.call(
                system_prompt=OPTIMIZER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=settings.generation.optimizer_max_tokens,
                max_retry=3,
                timeout=settings.generation.optimizer_timeout,
            )
        except LLMError as e:
            logger.error(f"优化调用失败: {e}")
            return OptimizerOutput(
                root_cause_analysis=f"优化调用失败: {e}",
                prompt_candidates=[],
            )

        # 3. 解析JSON结果：先本地提取，失败再用LLM修复
        parsed = extract_json(raw_content)
        if parsed is None:
            logger.warning(f"优化结果本地JSON解析失败，raw_content长度={len(raw_content)}字符")
            logger.debug(f"raw_content前500字符:\n{raw_content[:500]}")
            try:
                parsed = self.llm.call_json(
                    system_prompt="仅提取并返回JSON内容，不做任何修改。",
                    user_prompt=f"提取以下内容中的JSON部分：\n{raw_content}",
                    temperature=0.0,
                    max_retry=1,
                    timeout=settings.generation.optimizer_timeout,
                )
            except LLMError:
                logger.error("优化结果JSON解析失败（本地提取+LLM修复均失败）")
                return OptimizerOutput(
                    root_cause_analysis="优化结果JSON解析失败",
                    prompt_candidates=[],
                )

        # 4. 构建候选Prompt集
        try:
            root_cause = parsed.get("root_cause_analysis", "")
            candidates = []
            for c in parsed.get("prompt_candidates", []):
                opt_prompt = c.get("optimized_prompt", {})
                candidate = OptimizedPromptCandidate(
                    candidate_id=c.get("candidate_id", f"candidate_{len(candidates)+1}"),
                    optimization_strategy=c.get("optimization_strategy", ""),
                    target_errors=c.get("target_errors", ""),
                    optimized_prompt=PromptModules(
                        role=opt_prompt.get("role", ""),
                        task=opt_prompt.get("task", ""),
                        constraints=opt_prompt.get("constraints", ""),
                        evaluation=opt_prompt.get("evaluation", ""),
                        few_shot=opt_prompt.get("few_shot", ""),
                        format=opt_prompt.get("format", ""),
                    ),
                    optimization_explanation=c.get("optimization_explanation", ""),
                )
                candidates.append(candidate)

            # 5. 候选校验：模块完整性
            valid_candidates = []
            for candidate in candidates:
                missing = candidate.optimized_prompt.validate_completeness()
                if missing:
                    logger.warning(f"候选 {candidate.candidate_id} 模块不完整，已过滤: {missing}")
                else:
                    valid_candidates.append(candidate)

            if not valid_candidates:
                logger.warning("所有候选Prompt均未通过校验")

            logger.info(f"优化完成，生成 {len(valid_candidates)}/{len(candidates)} 个有效候选")

            return OptimizerOutput(
                root_cause_analysis=root_cause,
                prompt_candidates=valid_candidates,
            )

        except (KeyError, TypeError, ValueError) as e:
            logger.error(f"优化结果结构解析异常: {e}")
            return OptimizerOutput(
                root_cause_analysis=f"优化结果解析异常: {e}",
                prompt_candidates=[],
            )

    def prescreen_candidates(
        self,
        candidates: list[OptimizedPromptCandidate],
    ) -> list[OptimizedPromptCandidate]:
        """
        预筛选机制：从四个维度预评分，过滤不合格候选。
        维度：核心问题解决度、原有能力保留度、模块化合规性、逻辑一致性
        """
        screened = []
        for candidate in candidates:
            score = self._quick_prescore(candidate)
            if score >= 3:  # 4维度，至少3项通过
                screened.append(candidate)
            else:
                logger.info(f"候选 {candidate.candidate_id} 预筛选未通过（得分{score}/4）")

        return screened

    def _quick_prescore(self, candidate: OptimizedPromptCandidate) -> int:
        """快速预评分（简化版，基于启发式规则）"""
        score = 0
        prompt = candidate.optimized_prompt

        # 核心问题解决度：optimization_explanation不为空
        if candidate.optimization_explanation and len(candidate.optimization_explanation) > 20:
            score += 1

        # 原有能力保留度：所有模块都有内容
        if not prompt.validate_completeness():
            score += 1

        # 模块化合规性：6个模块都有实质内容
        all_non_empty = all(
            getattr(prompt, field) and len(getattr(prompt, field).strip()) > 10
            for field in prompt.model_fields
        )
        if all_non_empty:
            score += 1

        # 逻辑一致性：task和constraints不矛盾（简化检查）
        if prompt.task and prompt.constraints:
            score += 1

        return score

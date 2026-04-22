from __future__ import annotations

import asyncio
import json
import logging
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from src.agents.evaluator import EvaluatorAgent
from src.agents.generator import GeneratorAgent
from src.agents.optimizer import OptimizerAgent
from src.config.settings import settings
from src.schemas.common import (
    CurrentIterationInfo,
    DimensionScore,
    EvaluationStatus,
    EvaluatorInput,
    EvaluatorOutput,
    GeneratorInput,
    GeneratorOutput,
    IterationResult,
    OptimizationConfig,
    OptimizationReport,
    OptimizedPromptCandidate,
    OptimizerInput,
    OptimizerOutput,
    PromptModules,
    PromptVersion,
    SampleType,
    StopReason,
    StructuredCritique,
    TrajectoryEntry,
    TrajectoryMemory,
    ValidationItemResult,
    ValidationResult,
    WorstCase,
)
from src.strategies.optimization_strategies import get_default_strategies
from src.utils.llm_client import AsyncLLMClient, LLMClient
from src.utils.reporter import IterationReporter
from rich.console import Console
from rich.rule import Rule

console = Console()

logger = logging.getLogger(__name__)


class OuterLoopScheduler:
    """
    外循环调度器：整个系统的管控大脑。

    核心职责：
    - 版本管理（每轮Prompt版本唯一可追溯）
    - 迭代调度（触发内循环、结果聚合、Agent C优化）
    - 多维度停止条件判断
    - 异常熔断
    - 结果归档
    """

    def __init__(
        self,
        task_id: str,
        task_definition: str,
        initial_prompt: PromptModules,
        input_data_list: list[dict],
        rubric_config: dict,
        validation_data_list: Optional[list] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.task_id = task_id
        self.task_definition = task_definition
        self.current_prompt = PromptVersion(version="v1.0", modules=initial_prompt)
        self.initial_prompt = initial_prompt
        self.input_data_list = input_data_list
        self.rubric_config = rubric_config
        self.validation_data_list = validation_data_list or []

        # 动态重采样状态
        self.current_train_data: list = []
        self.current_val_data: list = []
        self.resampling_enabled = settings.resampling.enabled
        self.resampling_history: list[dict] = []  # 每轮的 train/val 划分记录

        # 初始化LLM客户端和Agent
        self.llm = llm_client or LLMClient()
        self.async_llm = AsyncLLMClient(max_concurrency=settings.max_concurrency)
        self.generator = GeneratorAgent(self.llm, self.async_llm)
        self.evaluator = EvaluatorAgent(self.llm, self.async_llm)
        self.optimizer = OptimizerAgent(self.llm)

        # 迭代状态
        self.iteration_results: list[IterationResult] = []
        self.score_progression: list[float] = []
        self.consecutive_decline_count = 0
        self.consecutive_plateau_count = 0
        self.all_trajectory: list[TrajectoryEntry] = []
        self._last_optimizer_output: OptimizerOutput | None = None

        # 全局最优 Prompt 保留（用于回退保护）
        self.global_best_prompt: PromptVersion = self.current_prompt
        self.global_best_score: float = 0.0
        self.global_best_round: int = 0
        self.consecutive_rollback_count: int = 0
        self.rollback_history: list[dict] = []  # 记录每次回退事件

        # 输出目录
        self.output_dir = Path("output") / task_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 迭代详细报告器
        self.reporter = IterationReporter(
            task_id=task_id,
            task_definition=task_definition,
            input_count=len(input_data_list),
            max_iteration=settings.iteration.max_iteration,
        )

    async def run(self) -> OptimizationReport:
        """
        启动优化循环，返回最终优化报告。
        """
        self.reporter.print_header()
        logger.info(f"初始Prompt版本: {self.current_prompt.version}")
        logger.info(f"最大迭代轮数: {settings.iteration.max_iteration}")

        prev_best_score = 0.0
        prev_result = None
        self._final_stop_reason: Optional[StopReason] = None

        for round_num in range(1, settings.iteration.max_iteration + 1):
            is_opt_round = round_num > 1
            self.reporter.print_round_start(
                round_num, self.current_prompt.version, is_opt_round
            )
            logger.info(f"第 {round_num} 轮迭代开始 (版本: {self.current_prompt.version})")

            # 动态重采样：每轮随机划分 train/val
            self._resplit_data(round_num)
            if self.resampling_enabled:
                self.reporter.print_resampling_info(
                    [d.input_id for d in self.current_train_data],
                    [d.input_id for d in self.current_val_data],
                    round_num,
                )

            # 第1轮用初始Prompt；后续轮次用最优候选
            candidates = [self.current_prompt]

            if round_num > 1:
                # 调用Agent C生成候选
                candidates = self._run_optimizer(round_num)

            # 内循环：对每个候选Prompt执行生成 + 评估
            candidate_results = await self._run_inner_loop(candidates, round_num)

            # 结果聚合与优胜劣汰
            iteration_result = self._aggregate_results(candidate_results, round_num)

            # 填充动态重采样信息
            iteration_result.train_ids = [d.input_id for d in self.current_train_data]
            iteration_result.val_ids = [d.input_id for d in self.current_val_data]

            # 滚动验证：在 Val 集上跑当前最优候选的基线评分
            if self.current_val_data:
                val_score, val_details = await self._run_rolling_val(candidates, iteration_result)
                iteration_result.rolling_val_score = val_score
                iteration_result.rolling_val_details = val_details
            self.iteration_results.append(iteration_result)
            self.score_progression.append(iteration_result.weighted_avg_score)

            # 计算分数变化
            score_change = iteration_result.weighted_avg_score - prev_best_score

            # 打印详细排名、错误分布、维度对比
            self.reporter.print_ranking(iteration_result)
            self.reporter.print_error_distribution(iteration_result)
            self.reporter.print_dimension_comparison(iteration_result, prev_result)
            self.reporter.print_score_trend(self.score_progression, round_num)
            self.reporter.print_round_end(
                round_num, iteration_result, score_change, prev_best_score
            )

            # === 回退保护：候选分数低于全局最优时自动回退 ===
            best_candidate_id = iteration_result.best_candidate_id
            rollback_triggered = False
            rollback_config = settings.rollback

            if rollback_config.enabled and round_num > 1:
                current_score = iteration_result.weighted_avg_score
                threshold = self.global_best_score - rollback_config.tolerance

                if current_score < threshold:
                    # 新候选分数低于全局最优 - 容忍度，触发回退
                    rollback_triggered = True
                    self.consecutive_rollback_count += 1
                    old_version = self.current_prompt.version
                    self.current_prompt = PromptVersion(
                        version=f"v{round_num + 1}.0",
                        modules=self.global_best_prompt.modules,
                    )
                    logger.warning(
                        f"[回退保护] 第{round_num}轮最优候选分数 {current_score:.1f} "
                        f"< 全局最优 {self.global_best_score:.1f} - 容忍度 {rollback_config.tolerance:.1f}"
                    )
                    logger.warning(
                        f"[回退保护] 已回退到全局最优版本 {self.global_best_prompt.version}"
                        f"（第{self.global_best_round}轮，分数 {self.global_best_score:.1f}）"
                    )
                    logger.warning(
                        f"[回退保护] 累计回退次数: {self.consecutive_rollback_count}"
                    )
                    self.rollback_history.append({
                        "round": round_num,
                        "rejected_candidate": best_candidate_id,
                        "rejected_score": current_score,
                        "global_best_version": self.global_best_prompt.version,
                        "global_best_score": self.global_best_score,
                        "global_best_round": self.global_best_round,
                        "consecutive_rollback": self.consecutive_rollback_count,
                    })
                    console.print(
                        f"  [bold yellow]>> 回退保护触发: 分数 {current_score:.1f} < 全局最优 "
                        f"{self.global_best_score:.1f}，已回退到 {self.global_best_prompt.version}[/bold yellow]"
                    )
                    # 回退后跳过后续的 Prompt 更新逻辑
                    best_candidate_id = None  # 标记本轮未接受新候选

                    # 连续回退次数超限，终止迭代
                    if self.consecutive_rollback_count >= rollback_config.max_consecutive_rollback:
                        self._final_stop_reason = StopReason.ABILITY_DEGRADATION
                        logger.warning(
                            f"连续回退 {self.consecutive_rollback_count} 次达到上限，终止迭代"
                        )
                        console.print(
                            f"  [bold red]连续回退 {self.consecutive_rollback_count} 次达到上限，终止迭代[/bold red]"
                        )
                        self.iteration_results.append(iteration_result)
                        self.score_progression.append(iteration_result.weighted_avg_score)
                        self._record_trajectory(round_num, iteration_result)
                        self._save_round_snapshot(round_num, iteration_result, candidates, candidate_results)
                        break
                else:
                    # 分数在容忍范围内或超过全局最优，重置连续回退计数
                    self.consecutive_rollback_count = 0

            if not rollback_triggered:
                # 更新当前最优Prompt
                if best_candidate_id and best_candidate_id != self.current_prompt.version:
                    for cand in candidates:
                        if cand.version == best_candidate_id:
                            self.current_prompt = cand
                            break

                # 更新全局最优
                if iteration_result.weighted_avg_score > self.global_best_score:
                    self.global_best_score = iteration_result.weighted_avg_score
                    self.global_best_prompt = self.current_prompt
                    self.global_best_round = round_num
                    logger.info(
                        f"[全局最优更新] 新最优版本 {self.global_best_prompt.version}，"
                        f"分数 {self.global_best_score:.1f}（第{round_num}轮）"
                    )

            # 记录轨迹
            self._record_trajectory(round_num, iteration_result)

            # 每轮保存当前最优 Prompt 快照（含所有候选 Prompt + case 输出）
            self._save_round_snapshot(round_num, iteration_result, candidates, candidate_results)

            # 更新历史最佳（用于分数变化计算和停止条件）
            if iteration_result.weighted_avg_score > prev_best_score:
                prev_best_score = iteration_result.weighted_avg_score
            prev_result = iteration_result

            # 停止条件判断
            stop_reason = self._check_stop_conditions(round_num, iteration_result)
            if stop_reason:
                self._final_stop_reason = stop_reason
                logger.info(f"\n迭代终止，原因: {stop_reason.value}")
                break

            # 熔断检查
            if self._check_circuit_breaker(iteration_result):
                self._final_stop_reason = StopReason.CIRCUIT_BREAK
                logger.info("\n触发异常熔断，终止迭代")
                break

            # 版本递增（仅在未选出新最优候选时递增）
            if best_candidate_id == self.current_prompt.version:
                self.current_prompt = PromptVersion(
                    version=f"v{round_num + 1}.0",
                    modules=self.current_prompt.modules,
                )

        # 结果归档
        report = self._generate_report()
        self._archive_results(report)
        self.reporter.print_final_report(report)

        # 验证集对比（优化前后）
        validation_result = None
        if self.validation_data_list:
            validation_result = self._run_validation(report)

        return report

    def _run_optimizer(self, round_num: int) -> list[PromptVersion]:
        """调用Agent C生成候选Prompt集"""
        logger.info("调用Agent C生成候选Prompt...")

        # 构建轨迹记忆
        trajectory_memory = self._build_trajectory_memory()

        # 构建迭代信息
        prev_result = self.iteration_results[-1] if self.iteration_results else None
        score_change = 0.0
        if prev_result and len(self.score_progression) >= 2:
            score_change = self.score_progression[-1] - self.score_progression[-2]

        # 统计高频错误
        top3_errors = self._get_top3_high_freq_errors(prev_result)
        worst_cases = self._get_worst_cases(prev_result)

        current_iteration_info = CurrentIterationInfo(
            iteration_round=round_num,
            max_iteration=settings.iteration.max_iteration,
            top3_high_freq_errors=top3_errors,
            worst_cases=worst_cases,
            score_change=score_change,
        )

        optimizer_input = OptimizerInput(
            task_definition=self.task_definition,
            current_prompt=self.current_prompt,
            trajectory_memory=trajectory_memory,
            current_iteration_info=current_iteration_info,
            optimization_config=OptimizationConfig(
                candidate_count=settings.iteration.candidate_count,
                optimization_strategies=get_default_strategies(),
                beam_search_width=settings.iteration.beam_search_width,
                min_score_improvement=settings.iteration.min_score_improvement,
            ),
        )

        optimizer_output = self.optimizer.optimize(optimizer_input)
        self._last_optimizer_output = optimizer_output

        # 打印根因分析和候选详情
        self.reporter.print_optimizer_analysis(optimizer_output)

        if not optimizer_output.prompt_candidates:
            logger.warning("Agent C未生成有效候选，沿用当前Prompt")
            console.print("  [yellow]Agent C未生成有效候选，沿用当前Prompt[/yellow]")
            return [self.current_prompt]

        # 预筛选
        screened = self.optimizer.prescreen_candidates(optimizer_output.prompt_candidates)

        if not screened:
            logger.warning("预筛选后无有效候选，使用原始候选")
            screened = optimizer_output.prompt_candidates

        # 转换为PromptVersion
        candidates = []
        for i, cand in enumerate(screened[:settings.iteration.candidate_count]):
            version = PromptVersion(
                version=f"v{round_num}.{i+1}",
                modules=cand.optimized_prompt,
            )
            candidates.append(version)

        self.reporter.print_candidates(candidates, optimizer_output)
        return candidates

    def _resplit_data(self, round_num: int):
        """
        动态重采样：每轮随机划分 input_data 为 train + val。
        支持按 sample_type 分层抽样，确保每类样本在 train/val 中比例一致。
        """
        if not self.resampling_enabled:
            self.current_train_data = list(self.input_data_list)
            self.current_val_data = []
            return

        data = list(self.input_data_list)
        train_ratio = settings.resampling.train_ratio
        base_seed = settings.resampling.seed

        # 每轮用不同种子实现不同混洗
        rng = random.Random(base_seed + round_num)

        if settings.resampling.stratified:
            # 分层抽样：按 sample_type 分组，每组按比例划分
            from collections import defaultdict
            groups = defaultdict(list)
            for item in data:
                groups[item.sample_type.value].append(item)

            train_list = []
            val_list = []
            for sample_type, items in groups.items():
                rng.shuffle(items)
                split_idx = max(1, round(len(items) * train_ratio))
                train_list.extend(items[:split_idx])
                val_list.extend(items[split_idx:])

            # 最终再混洗一次
            rng.shuffle(train_list)
            rng.shuffle(val_list)
        else:
            rng.shuffle(data)
            split_idx = max(1, round(len(data) * train_ratio))
            train_list = data[:split_idx]
            val_list = data[split_idx:]

        self.current_train_data = train_list
        self.current_val_data = val_list

        # 记录划分历史
        split_record = {
            "round": round_num,
            "train_ids": [d.input_id for d in train_list],
            "val_ids": [d.input_id for d in val_list],
            "train_count": len(train_list),
            "val_count": len(val_list),
        }
        self.resampling_history.append(split_record)

        logger.info(f"第 {round_num} 轮数据重采样: "
                     f"Train={len(train_list)}条 [{', '.join(d.input_id for d in train_list)}], "
                     f"Val={len(val_list)}条 [{', '.join(d.input_id for d in val_list)}]")

    async def _run_inner_loop(
        self,
        candidates: list[PromptVersion],
        round_num: int,
    ) -> dict[str, dict]:
        """
        内循环（异步并发）：对所有候选Prompt × 所有Train数据并行执行生成+评估。
        所有 (candidate, data_item) 对之间完全独立，使用 asyncio.gather 并行调度。
        """
        results = {}
        train_data = self.current_train_data

        async def process_one(candidate: PromptVersion, data_item) -> dict:
            """处理单个 (candidate, data_item) 对，返回 case_output 字典"""
            case_output = {"input_id": data_item.input_id}

            gen_input = GeneratorInput(
                task_id=self.task_id,
                prompt_version=candidate.version,
                prompt_content=candidate.modules,
                input_data=data_item,
            )
            gen_output = await self.generator.async_generate(gen_input)

            if gen_output.generation_status == "exception":
                exc_type = gen_output.exception_info.exception_type if gen_output.exception_info else 'unknown'
                self.reporter.print_generation_result(
                    data_item.input_id, "error", exception_info=exc_type
                )
                logger.warning(f"  生成异常: input_id={data_item.input_id}, 原因={exc_type}")
                case_output.update({
                    "status": "generation_exception",
                    "exception_type": exc_type,
                    "generation_content": "",
                })
                return case_output

            eval_input = EvaluatorInput(
                task_id=self.task_id,
                input_id=data_item.input_id,
                prompt_version=candidate.version,
                task_definition=self.task_definition,
                input_content=data_item.input_content,
                golden_output=data_item.golden_output,
                actual_output=gen_output.generation_content,
                rubric_config=self.rubric_config,
            )
            eval_output = await self.evaluator.async_evaluate(eval_input)

            if eval_output.evaluation_status == "success":
                self.reporter.print_generation_result(
                    data_item.input_id, "success",
                    content_len=len(gen_output.generation_content)
                )
                self.reporter.print_evaluation_result(
                    data_item.input_id,
                    eval_output.overall_score,
                    eval_output.dimension_scores,
                    eval_output.structured_critique,
                )
                case_output.update({
                    "status": eval_output.evaluation_status.value,
                    "generation_content": gen_output.generation_content,
                    "overall_score": eval_output.overall_score,
                    "dimension_scores": [ds.model_dump() for ds in eval_output.dimension_scores],
                    "structured_critique": [c.model_dump() for c in eval_output.structured_critique],
                    "exception_info": None,
                })
            else:
                self.reporter.print_generation_result(
                    data_item.input_id, "error",
                    exception_info=eval_output.exception_info
                )
                case_output.update({
                    "status": eval_output.evaluation_status.value,
                    "generation_content": gen_output.generation_content,
                    "overall_score": None,
                    "dimension_scores": [],
                    "structured_critique": [],
                    "exception_info": eval_output.exception_info,
                })

            return case_output, eval_output

        for candidate in candidates:
            self.reporter.print_inner_loop_start(candidate.version)
            logger.info(f"内循环: 测试候选 {candidate.version}")

            tasks = [process_one(candidate, data_item) for data_item in train_data]
            task_results = await asyncio.gather(*tasks)

            evaluations = []
            gen_exception_count = 0
            eval_scores = []
            case_outputs = []

            for result in task_results:
                if isinstance(result, tuple):
                    case_output, eval_output = result
                    if eval_output.evaluation_status == "success":
                        evaluations.append(eval_output)
                        eval_scores.append(eval_output.overall_score)
                    elif case_output.get("status") == "generation_exception":
                        gen_exception_count += 1
                    case_outputs.append(case_output)
                else:
                    if result.get("status") == "generation_exception":
                        gen_exception_count += 1
                    case_outputs.append(result)

            total_inputs = len(train_data)
            self.reporter.print_candidate_summary(
                candidate.version, eval_scores, total_inputs - gen_exception_count, total_inputs
            )

            results[candidate.version] = {
                "evaluations": evaluations,
                "generation_exception_count": gen_exception_count,
                "total_inputs": total_inputs,
                "case_outputs": case_outputs,
            }

        return results

    async def _run_rolling_val(
        self,
        candidates: list[PromptVersion],
        iteration_result: IterationResult,
    ) -> tuple[float, list[dict]]:
        """
        滚动验证（异步并发）：在本轮 Val 集上并行跑所有数据点的生成+评估。
        """
        best_version = iteration_result.best_candidate_id
        best_candidate = None
        for cand in candidates:
            if cand.version == best_version:
                best_candidate = cand
                break
        if not best_candidate:
            best_candidate = candidates[0]

        val_data = self.current_val_data

        self.reporter.print_rolling_val_start(
            len(val_data),
            [d.input_id for d in val_data],
        )

        tasks = [self._async_generate_and_evaluate(d, best_candidate.modules, best_candidate.version)
                 for d in val_data]
        task_results = await asyncio.gather(*tasks)

        val_details = []
        val_scores = []

        for data_item, result in zip(val_data, task_results):
            detail = {
                "input_id": data_item.input_id,
                "sample_type": data_item.sample_type.value,
                "score": result["score"],
                "exception": result.get("exception", ""),
            }
            val_details.append(detail)

            if not result.get("exception"):
                val_scores.append(result["score"])
                self.reporter.print_rolling_val_result(
                    data_item.input_id, result["score"]
                )
            else:
                self.reporter.print_rolling_val_result(
                    data_item.input_id, 0, exception=result["exception"]
                )

        val_avg = sum(val_scores) / len(val_scores) if val_scores else 0.0

        train_score = iteration_result.weighted_avg_score
        overfitting_gap = train_score - val_avg
        self.reporter.print_rolling_val_summary(
            val_avg, train_score, overfitting_gap
        )

        logger.info(f"滚动验证: Val均分={val_avg:.1f}, Train均分={train_score:.1f}, "
                     f"Gap={overfitting_gap:+.1f}")

        return round(val_avg, 2), val_details

    def _aggregate_results(
        self,
        candidate_results: dict[str, dict],
        round_num: int,
    ) -> IterationResult:
        """结果聚合与优胜劣汰"""
        candidate_scores = {}
        candidate_score_variance = {}
        candidate_boundary_pass_rate = {}
        all_evals = []

        for version, data in candidate_results.items():
            evals = data["evaluations"]
            all_evals.extend(evals)

            if not evals:
                candidate_scores[version] = 0.0
                candidate_score_variance[version] = 0.0
                candidate_boundary_pass_rate[version] = 0.0
                continue

            # 加权平均分（困难/边界case权重2倍）
            scores = []
            weights = []
            boundary_scores = []
            for ev in evals:
                score = ev.overall_score
                # 查找对应输入数据获取sample_type
                weight = 1.0
                for data_item in self.input_data_list:
                    if data_item.input_id == ev.input_id:
                        if data_item.sample_type in (SampleType.HARD, SampleType.BOUNDARY):
                            weight = 2.0
                        break
                scores.append(score)
                weights.append(weight)
                boundary_scores.append(score)

            weighted_avg = np.average(scores, weights=weights) if scores else 0
            candidate_scores[version] = round(weighted_avg, 2)
            candidate_score_variance[version] = round(float(np.var(scores)), 2) if len(scores) > 1 else 0.0
            candidate_boundary_pass_rate[version] = round(
                sum(1 for s in boundary_scores if s >= 80) / len(boundary_scores) * 100, 2
            ) if boundary_scores else 0.0

        # 优胜劣汰：多维度排序
        best_version = self._select_best_candidate(candidate_scores, candidate_score_variance, candidate_boundary_pass_rate)

        # 计算整体异常率
        total_gen = sum(d["total_inputs"] for d in candidate_results.values())
        total_gen_exceptions = sum(d["generation_exception_count"] for d in candidate_results.values())
        total_eval_exceptions = sum(1 for ev in all_evals if ev.evaluation_status == "exception")

        result = IterationResult(
            iteration_round=round_num,
            prompt_version=best_version,
            candidate_scores=candidate_scores,
            candidate_score_variance=candidate_score_variance,
            candidate_boundary_pass_rate=candidate_boundary_pass_rate,
            best_candidate_id=best_version,
            weighted_avg_score=candidate_scores.get(best_version, 0.0),
            all_evaluation_results=all_evals,
            generation_exception_rate=total_gen_exceptions / total_gen if total_gen > 0 else 0.0,
            evaluation_exception_rate=total_eval_exceptions / len(all_evals) if all_evals else 0.0,
        )

        logger.info(f"第{round_num}轮聚合完成，最优候选: {best_version}")

        return result

    def _select_best_candidate(
        self,
        scores: dict[str, float],
        variances: dict[str, float],
        boundary_rates: dict[str, float],
    ) -> str:
        """多维度排序选最优候选"""
        if not scores:
            return ""

        # 按优先级排序：加权均分 > 方差(小优) > 边界通过率
        candidates = sorted(scores.keys(), key=lambda v: -scores[v])

        if len(candidates) == 1:
            return candidates[0]

        best = candidates[0]
        second = candidates[1]

        # 第一优先级：加权均分差距>1分直接选最高
        if scores[best] - scores[second] >= 1.0:
            return best

        # 第二优先级：均分差距<1分时，选方差小的
        if variances.get(best, 0) <= variances.get(second, 0):
            return best

        # 第三优先级：选边界通过率高的
        if boundary_rates.get(best, 0) >= boundary_rates.get(second, 0):
            return best

        return best

    def _build_trajectory_memory(self) -> TrajectoryMemory:
        """构建轨迹记忆"""
        # 最近N轮轨迹
        recent = self.all_trajectory[-settings.trajectory.window_size:] if self.all_trajectory else []

        # 历史最佳（按分数排序取Top N）
        sorted_all = sorted(self.all_trajectory, key=lambda t: -t.overall_score)
        best_history = sorted_all[:settings.trajectory.best_history_count] if sorted_all else []

        # 与当前高频错误相关的历史轨迹
        related = []
        if self.iteration_results:
            top3 = self._get_top3_high_freq_errors(self.iteration_results[-1])
            for entry in self.all_trajectory:
                if any(err in entry.top3_high_freq_errors for err in top3):
                    related.append(entry)
            related = related[:3]

        return TrajectoryMemory(
            recent_trajectory=recent,
            best_history_trajectory=best_history,
            related_experience_trajectory=related,
        )

    def _get_top3_high_freq_errors(self, result: Optional[IterationResult]) -> list[str]:
        """从评估结果中提取Top3高频错误"""
        if not result or not result.all_evaluation_results:
            return []

        error_counter = Counter()
        for ev in result.all_evaluation_results:
            if ev.evaluation_status == "success":
                for critique in ev.structured_critique:
                    error_counter[critique.error_type] += critique.deduction_value

        top3 = error_counter.most_common(3)
        return [f"{err_type}(权重{weight:.1f})" for err_type, weight in top3]

    def _get_worst_cases(self, result: Optional[IterationResult]) -> list[WorstCase]:
        """获取最差Case"""
        if not result or not result.all_evaluation_results:
            return []

        sorted_evals = sorted(
            [ev for ev in result.all_evaluation_results if ev.evaluation_status == "success"],
            key=lambda ev: ev.overall_score,
        )
        worst = []
        for ev in sorted_evals[:3]:
            golden = ""
            actual = ""
            for data_item in self.input_data_list:
                if data_item.input_id == ev.input_id:
                    golden = data_item.golden_output
                    break
            worst.append(WorstCase(
                input_id=ev.input_id,
                actual_output=ev.actual_output[:200],
                golden_output=golden[:200],
                score=ev.overall_score,
                critique=ev.structured_critique,
            ))
        return worst

    def _record_trajectory(self, round_num: int, result: IterationResult):
        """记录迭代轨迹"""
        # 计算各维度平均分
        dim_avg = {}
        for ev in result.all_evaluation_results:
            if ev.evaluation_status == "success":
                for ds in ev.dimension_scores:
                    if ds.dimension_name not in dim_avg:
                        dim_avg[ds.dimension_name] = []
                    dim_avg[ds.dimension_name].append(ds.score)

        dim_avg_scores = {}
        for name, scores in dim_avg.items():
            dim_avg_scores[name] = round(float(np.mean(scores)), 2)

        top3 = self._get_top3_high_freq_errors(result)

        entry = TrajectoryEntry(
            version=result.prompt_version,
            overall_score=result.weighted_avg_score,
            dimension_avg_scores=dim_avg_scores,
            top3_high_freq_errors=top3,
            critique_summary=self._summarize_critiques(result),
            iteration_round=round_num,
        )
        self.all_trajectory.append(entry)

    def _summarize_critiques(self, result: IterationResult) -> str:
        """摘要核心Critique"""
        all_critiques = []
        for ev in result.all_evaluation_results:
            if ev.evaluation_status == "success":
                for c in ev.structured_critique:
                    if c.deduction_value >= 5:
                        all_critiques.append(f"[{c.error_type}] {c.optimization_direction}")

        if not all_critiques:
            return "无显著错误"
        return "; ".join(all_critiques[:10])

    def _check_stop_conditions(self, round_num: int, result: IterationResult) -> Optional[StopReason]:
        """多维度停止条件判断"""
        # 1. 迭代轮次达到预设最大值
        if round_num >= settings.iteration.max_iteration:
            return StopReason.MAX_ITERATION

        # 2. 加权平均分达到目标值
        if result.weighted_avg_score >= settings.iteration.target_score:
            return StopReason.TARGET_REACHED

        # 3. 连续2轮分数真正停滞（无有效提升）
        #    原逻辑用 abs() 导致"上涨但幅度不够大"也被视为停滞，不合理
        #    改为：仅在分数下降或微涨（< 阈值）且无持续上升态势时才计数
        if len(self.score_progression) >= 2:
            diff = self.score_progression[-1] - self.score_progression[-2]
            if diff < settings.iteration.min_score_improvement:
                self.consecutive_plateau_count += 1
                if self.consecutive_plateau_count >= 3:
                    return StopReason.SCORE_PLATEAU
            else:
                self.consecutive_plateau_count = 0

        # 4. 连续2轮分数下降
        if (len(self.score_progression) >= 2
                and self.score_progression[-1] < self.score_progression[-2]):
            self.consecutive_decline_count += 1
            if self.consecutive_decline_count >= 2:
                return StopReason.ABILITY_DEGRADATION
        else:
            self.consecutive_decline_count = 0

        # 5. 无显著错误
        has_significant_error = False
        for ev in result.all_evaluation_results:
            if ev.evaluation_status == "success":
                for c in ev.structured_critique:
                    if c.deduction_value >= 5:
                        has_significant_error = True
                        break
            if has_significant_error:
                break
        if not has_significant_error and result.all_evaluation_results:
            return StopReason.NO_SIGNIFICANT_ERRORS

        return None

    def _check_circuit_breaker(self, result: IterationResult) -> bool:
        """异常熔断检查"""
        triggered = False

        # 评估异常率超阈值
        if result.evaluation_exception_rate > settings.circuit_breaker.evaluation_exception_rate_threshold:
            logger.warning(f"熔断: 评估异常率 {result.evaluation_exception_rate:.1%} "
                           f"> 阈值 {settings.circuit_breaker.evaluation_exception_rate_threshold:.1%}")
            triggered = True

        # 生成异常率超阈值
        if result.generation_exception_rate > settings.circuit_breaker.generation_exception_rate_threshold:
            logger.warning(f"熔断: 生成异常率 {result.generation_exception_rate:.1%} "
                           f"> 阈值 {settings.circuit_breaker.generation_exception_rate_threshold:.1%}")
            triggered = True

        return triggered

    def _generate_report(self) -> OptimizationReport:
        """生成优化报告——直接使用全局最优 Prompt，无需回溯"""
        # 全局最优在迭代过程中实时维护，直接使用
        best_score = self.global_best_score
        best_prompt = self.global_best_prompt.modules
        best_version = self.global_best_prompt.version

        # 判断停止原因：优先使用实际记录的原因，避免推断错误
        if self._final_stop_reason:
            stop_reason = self._final_stop_reason
        else:
            stop_reason = StopReason.MAX_ITERATION
            if self.iteration_results:
                last = self.iteration_results[-1]
                if self.consecutive_decline_count >= 2:
                    stop_reason = StopReason.ABILITY_DEGRADATION
                elif self.consecutive_plateau_count >= 2:
                    stop_reason = StopReason.SCORE_PLATEAU
                elif best_score >= settings.iteration.target_score:
                    stop_reason = StopReason.TARGET_REACHED

        return OptimizationReport(
            total_iterations=len(self.iteration_results),
            stop_reason=stop_reason,
            best_prompt_version=best_version,
            best_prompt=best_prompt,
            best_weighted_avg_score=best_score,
            score_progression=self.score_progression,
            iteration_results=self.iteration_results,
        )

    def _archive_results(self, report: OptimizationReport):
        """结果归档"""
        # 保存优化报告
        report_file = self.output_dir / "optimization_report.json"
        report_dict = report.model_dump()

        # 序列化Pydantic模型
        def serialize(obj):
            if hasattr(obj, 'model_dump'):
                return obj.model_dump()
            if isinstance(obj, Path):
                return str(obj)
            return str(obj)

        report_file.write_text(json.dumps(report_dict, default=serialize, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"优化报告已保存: {report_file}")

        # 保存最优Prompt
        prompt_file = self.output_dir / "best_prompt.txt"
        prompt_file.write_text(report.best_prompt.build_prompt_text(), encoding="utf-8")
        logger.info(f"最优Prompt已保存: {prompt_file}")

        # 保存分数走势
        progression_file = self.output_dir / "score_progression.json"
        progression_file.write_text(
            json.dumps(report.score_progression, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 保存重采样历史（每轮的 train/val 划分）
        if self.resampling_enabled and self.resampling_history:
            resampling_file = self.output_dir / "resampling_history.json"
            resampling_file.write_text(
                json.dumps(self.resampling_history, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info(f"重采样历史已保存: {resampling_file}")

        # 保存每轮详细日志
        self._save_detailed_log(report)

        logger.info(f"优化完成，结果目录: {self.output_dir}")

    def _run_validation(self, report: OptimizationReport) -> ValidationResult:
        """
        验证集对比：用初始Prompt和最优Prompt分别在验证集上生成+评估，
        对比优化前后的分数变化，验证优化有效性。
        """
        console.print()
        console.print(Rule("[bold cyan] 验证集对比测试 [/bold cyan]", style="cyan"))

        best_prompt = report.best_prompt
        initial_prompt = self.initial_prompt

        logger.info(f"开始验证集对比测试，验证数据量: {len(self.validation_data_list)}")
        logger.info(f"  基线Prompt: v1.0（初始）")
        logger.info(f"  优化Prompt: {report.best_prompt_version}（最优）")

        items = []

        for data_item in self.validation_data_list:
            # ---- 基线Prompt生成 + 评估 ----
            baseline_result = self._generate_and_evaluate(
                data_item, initial_prompt, "v1.0"
            )

            # ---- 最优Prompt生成 + 评估 ----
            optimized_result = self._generate_and_evaluate(
                data_item, best_prompt, report.best_prompt_version
            )

            item = ValidationItemResult(
                input_id=data_item.input_id,
                sample_type=data_item.sample_type.value,
                input_content=data_item.input_content[:100],
                golden_output=data_item.golden_output[:200],
                baseline_output=baseline_result["content"],
                optimized_output=optimized_result["content"],
                baseline_score=baseline_result["score"],
                optimized_score=optimized_result["score"],
                score_change=round(optimized_result["score"] - baseline_result["score"], 2),
                baseline_dimension_scores=baseline_result["dim_scores"],
                optimized_dimension_scores=optimized_result["dim_scores"],
                generation_exception=optimized_result.get("exception", ""),
            )
            items.append(item)

        # 统计汇总
        improved = sum(1 for i in items if i.score_change > 1)
        declined = sum(1 for i in items if i.score_change < -1)
        unchanged = len(items) - improved - declined

        baseline_avg = sum(i.baseline_score for i in items) / len(items) if items else 0
        optimized_avg = sum(i.optimized_score for i in items) / len(items) if items else 0

        validation_result = ValidationResult(
            task_id=self.task_id,
            validation_count=len(items),
            baseline_avg_score=round(baseline_avg, 2),
            optimized_avg_score=round(optimized_avg, 2),
            score_improvement=round(optimized_avg - baseline_avg, 2),
            improved_count=improved,
            declined_count=declined,
            unchanged_count=unchanged,
            items=items,
            baseline_prompt_version="v1.0",
            optimized_prompt_version=report.best_prompt_version,
        )

        # 打印和保存
        self.reporter.print_validation_result(validation_result)
        self._save_validation_result(validation_result)

        logger.info(f"验证集对比完成: 基线均分={baseline_avg:.1f}, 优化均分={optimized_avg:.1f}, "
                     f"提升={optimized_avg - baseline_avg:+.1f}")

        return validation_result

    def _generate_and_evaluate(
        self,
        data_item,
        prompt_modules: PromptModules,
        version_label: str,
    ) -> dict:
        """对单条数据执行生成+评估（同步版本，用于验证集对比）"""
        result = {"content": "", "score": 0.0, "dim_scores": [], "exception": ""}

        gen_input = GeneratorInput(
            task_id=self.task_id,
            prompt_version=version_label,
            prompt_content=prompt_modules,
            input_data=data_item,
        )
        gen_output = self.generator.generate(gen_input)

        if gen_output.generation_status == "exception":
            exc_type = gen_output.exception_info.exception_type if gen_output.exception_info else "unknown"
            result["exception"] = f"generation_{exc_type}"
            logger.warning(f"  验证生成异常: input_id={data_item.input_id}, 原因={exc_type}")
            return result

        result["content"] = gen_output.generation_content

        eval_input = EvaluatorInput(
            task_id=self.task_id,
            input_id=data_item.input_id,
            prompt_version=version_label,
            task_definition=self.task_definition,
            input_content=data_item.input_content,
            golden_output=data_item.golden_output,
            actual_output=gen_output.generation_content,
            rubric_config=self.rubric_config,
        )
        eval_output = self.evaluator.evaluate(eval_input)

        if eval_output.evaluation_status == "success":
            result["score"] = eval_output.overall_score
            result["dim_scores"] = eval_output.dimension_scores
        else:
            result["exception"] = f"evaluation_{eval_output.exception_info}"
            logger.warning(f"  验证评估异常: input_id={data_item.input_id}")

        return result

    async def _async_generate_and_evaluate(
        self,
        data_item,
        prompt_modules: PromptModules,
        version_label: str,
    ) -> dict:
        """对单条数据执行生成+评估（异步版本）"""
        result = {"content": "", "score": 0.0, "dim_scores": [], "exception": ""}

        gen_input = GeneratorInput(
            task_id=self.task_id,
            prompt_version=version_label,
            prompt_content=prompt_modules,
            input_data=data_item,
        )
        gen_output = await self.generator.async_generate(gen_input)

        if gen_output.generation_status == "exception":
            exc_type = gen_output.exception_info.exception_type if gen_output.exception_info else "unknown"
            result["exception"] = f"generation_{exc_type}"
            return result

        result["content"] = gen_output.generation_content

        eval_input = EvaluatorInput(
            task_id=self.task_id,
            input_id=data_item.input_id,
            prompt_version=version_label,
            task_definition=self.task_definition,
            input_content=data_item.input_content,
            golden_output=data_item.golden_output,
            actual_output=gen_output.generation_content,
            rubric_config=self.rubric_config,
        )
        eval_output = await self.evaluator.async_evaluate(eval_input)

        if eval_output.evaluation_status == "success":
            result["score"] = eval_output.overall_score
            result["dim_scores"] = eval_output.dimension_scores
        else:
            result["exception"] = f"evaluation_{eval_output.exception_info}"

        return result

    def _save_validation_result(self, validation_result: ValidationResult):
        """保存验证集对比结果"""
        # 保存完整JSON
        val_file = self.output_dir / "validation_result.json"
        val_dict = validation_result.model_dump()

        def serialize(obj):
            if hasattr(obj, 'model_dump'):
                return obj.model_dump()
            return str(obj)

        val_file.write_text(
            json.dumps(val_dict, default=serialize, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 保存简化版文本对比
        text_lines = []
        text_lines.append("=" * 70)
        text_lines.append("  验证集优化前后对比")
        text_lines.append("=" * 70)
        text_lines.append(f"基线Prompt: {validation_result.baseline_prompt_version}")
        text_lines.append(f"优化Prompt: {validation_result.optimized_prompt_version}")
        text_lines.append(f"验证数据量: {validation_result.validation_count}")
        text_lines.append(f"基线均分:   {validation_result.baseline_avg_score:.1f}")
        text_lines.append(f"优化均分:   {validation_result.optimized_avg_score:.1f}")
        text_lines.append(f"分数提升:   {validation_result.score_improvement:+.1f}")
        text_lines.append(f"提升/下降/持平: {validation_result.improved_count}/{validation_result.declined_count}/{validation_result.unchanged_count}")
        text_lines.append("")

        for item in validation_result.items:
            arrow = "↑" if item.score_change > 1 else ("↓" if item.score_change < -1 else "→")
            text_lines.append(f"  {item.input_id} [{item.sample_type}] "
                              f"基线={item.baseline_score:.1f} → 优化={item.optimized_score:.1f} "
                              f"({arrow}{abs(item.score_change):.1f})")
            if item.generation_exception:
                text_lines.append(f"    异常: {item.generation_exception}")

        text_file = self.output_dir / "validation_comparison.txt"
        text_file.write_text("\n".join(text_lines), encoding="utf-8")
        logger.info(f"验证结果已保存: {val_file}")

    def _save_round_snapshot(self, round_num: int, result: IterationResult,
                             candidates: list[PromptVersion],
                             candidate_results: dict[str, dict]):
        """每轮结束后保存所有候选 Prompt 快照、case 输出和轮次摘要"""
        rounds_dir = self.output_dir / "rounds"
        rounds_dir.mkdir(parents=True, exist_ok=True)

        # ---- 保存所有候选 Prompt 及其 case 输出 ----
        candidates_data = []
        for cand in candidates:
            cand_dir = rounds_dir / cand.version
            cand_dir.mkdir(parents=True, exist_ok=True)

            # 候选 Prompt 文本
            (cand_dir / "prompt.txt").write_text(
                cand.modules.build_prompt_text(), encoding="utf-8"
            )
            # 候选 Prompt JSON
            (cand_dir / "prompt.json").write_text(
                json.dumps(cand.modules.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # ---- 保存该候选下所有 case 的生成输出和评估结果 ----
            cand_result = candidate_results.get(cand.version, {})
            case_outputs = cand_result.get("case_outputs", [])
            if case_outputs:
                (cand_dir / "cases_output.json").write_text(
                    json.dumps(case_outputs, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            cand_entry = {
                "version": cand.version,
                "prompt_file": f"rounds/{cand.version}/prompt.json",
                "is_best": cand.version == result.best_candidate_id,
                "cases_file": f"rounds/{cand.version}/cases_output.json" if case_outputs else None,
            }
            candidates_data.append(cand_entry)

        # ---- 保存 Agent C 的根因分析和候选策略信息 ----
        optimizer_info = {}
        if self._last_optimizer_output:
            opt = self._last_optimizer_output
            optimizer_info = {
                "root_cause_analysis": opt.root_cause_analysis,
                "candidates_detail": [
                    {
                        "candidate_id": c.candidate_id,
                        "optimization_strategy": c.optimization_strategy,
                        "target_errors": c.target_errors,
                        "optimization_explanation": c.optimization_explanation,
                    }
                    for c in opt.prompt_candidates
                ],
            }
            (rounds_dir / f"round_{round_num}_optimizer.json").write_text(
                json.dumps(optimizer_info, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # ---- 保存轮次摘要 ----
        summary = {
            "round": round_num,
            "prompt_version": self.current_prompt.version,
            "weighted_avg_score": result.weighted_avg_score,
            "best_candidate_id": result.best_candidate_id,
            "candidate_scores": result.candidate_scores,
            "candidate_score_variance": result.candidate_score_variance,
            "candidate_boundary_pass_rate": result.candidate_boundary_pass_rate,
            "generation_exception_rate": result.generation_exception_rate,
            "evaluation_exception_rate": result.evaluation_exception_rate,
            "candidates": candidates_data,
            "optimizer": optimizer_info,
            "resampling": {
                "enabled": self.resampling_enabled,
                "train_ids": result.train_ids,
                "val_ids": result.val_ids,
                "train_count": len(result.train_ids),
                "val_count": len(result.val_ids),
                "rolling_val_score": result.rolling_val_score,
                "rolling_val_details": result.rolling_val_details,
                "train_val_gap": round(result.weighted_avg_score - result.rolling_val_score, 2),
            },
        }
        summary_file = rounds_dir / f"round_{round_num}_summary.json"
        summary_file.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        logger.info(f"第 {round_num} 轮快照已保存: {rounds_dir}/round_{round_num}_summary.json")
        logger.info(f"  候选Prompt: {', '.join(c.version for c in candidates)}")

        # ---- 保存当前全局最优 Prompt（固定路径，每轮覆盖） ----
        latest_best_file = self.output_dir / "current_best_prompt.txt"
        latest_best_json = self.output_dir / "current_best_prompt.json"
        latest_best_file.write_text(self.current_prompt.modules.build_prompt_text(), encoding="utf-8")
        latest_best_json.write_text(
            json.dumps({
                "version": self.current_prompt.version,
                "updated_after_round": round_num,
                "weighted_avg_score": result.weighted_avg_score,
                "is_global_best": (self.current_prompt.version == self.global_best_prompt.version),
                "global_best_version": self.global_best_prompt.version,
                "global_best_score": self.global_best_score,
                "global_best_round": self.global_best_round,
                "modules": self.current_prompt.modules.model_dump(),
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # ---- 保存回退历史 ----
        if self.rollback_history:
            rollback_file = rounds_dir / "rollback_history.json"
            rollback_file.write_text(
                json.dumps(self.rollback_history, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _save_detailed_log(self, report: OptimizationReport):
        """保存每轮迭代的详细文本日志，方便回溯"""
        log_lines = []
        log_lines.append("=" * 70)
        log_lines.append("  多Agent Prompt自动优化系统 - 迭代详细日志")
        log_lines.append("=" * 70)
        log_lines.append(f"任务ID: {self.task_id}")
        log_lines.append(f"任务定义: {self.task_definition}")
        log_lines.append(f"输入数据: {len(self.input_data_list)} 条")
        log_lines.append(f"总迭代轮数: {report.total_iterations}")
        log_lines.append(f"停止原因: {report.stop_reason.value}")
        log_lines.append(f"最优版本: {report.best_prompt_version}")
        log_lines.append(f"最优分数: {report.best_weighted_avg_score:.2f}")
        log_lines.append(f"分数走势: {[f'{s:.1f}' for s in report.score_progression]}")
        log_lines.append("")

        for idx, ir in enumerate(report.iteration_results):
            round_num = ir.iteration_round
            log_lines.append("-" * 70)
            log_lines.append(f"  第 {round_num} 轮迭代详情")
            log_lines.append("-" * 70)

            # 候选排名
            log_lines.append(f"\n  [候选排名]")
            ranked = sorted(ir.candidate_scores.items(), key=lambda x: -x[1])
            for rank, (ver, score) in enumerate(ranked, 1):
                best_mark = " <- WIN" if ver == ir.best_candidate_id else ""
                variance = ir.candidate_score_variance.get(ver, 0)
                boundary = ir.candidate_boundary_pass_rate.get(ver, 0)
                log_lines.append(
                    f"    #{rank}  {ver:10s}  均分={score:6.1f}  "
                    f"方差={variance:6.1f}  边界通过率={boundary:5.1f}%{best_mark}"
                )

            # 每条评估详情
            log_lines.append(f"\n  [评估详情] (最优版本: {ir.best_candidate_id})")
            for ev in ir.all_evaluation_results:
                if ev.prompt_version != ir.best_candidate_id:
                    continue
                status = "OK" if ev.evaluation_status == "success" else "EXCEPTION"
                log_lines.append(f"\n    Case: {ev.input_id}  状态: {status}")
                if ev.evaluation_status == "success":
                    log_lines.append(f"    总分: {ev.overall_score:.1f}")
                    for ds in ev.dimension_scores:
                        log_lines.append(f"      {ds.dimension_name}: {ds.score:.1f}/{ds.full_score}  "
                                          f"({ds.deduction_reason})")
                    if ev.structured_critique:
                        log_lines.append(f"    扣分项:")
                        for c in ev.structured_critique:
                            log_lines.append(
                                f"      - [{c.error_type}] 扣{c.deduction_value:.0f}分  "
                                f"位点: {c.error_site}  "
                                f"方向: {c.optimization_direction}"
                            )

            # 维度均分
            dim_avg = {}
            for ev in ir.all_evaluation_results:
                if ev.prompt_version == ir.best_candidate_id and ev.evaluation_status == "success":
                    for ds in ev.dimension_scores:
                        dim_avg.setdefault(ds.dimension_name, []).append(ds.score)
            if dim_avg:
                log_lines.append(f"\n  [维度均分]")
                for name, scores in dim_avg.items():
                    log_lines.append(f"    {name}: {sum(scores)/len(scores):.1f}")

            log_lines.append("")

        # 最优Prompt
        log_lines.append("=" * 70)
        log_lines.append("  最优Prompt内容")
        log_lines.append("=" * 70)
        log_lines.append(report.best_prompt.build_prompt_text())

        # 写入文件
        detail_file = self.output_dir / "iteration_detail.log"
        detail_file.write_text("\n".join(log_lines), encoding="utf-8")
        logger.info(f"详细迭代日志已保存: {detail_file}")

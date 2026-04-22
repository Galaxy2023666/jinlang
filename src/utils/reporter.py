from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.columns import Columns
from rich.rule import Rule

if TYPE_CHECKING:
    from src.schemas.common import (
        EvaluatorOutput, IterationResult, OptimizerOutput,
        PromptModules, PromptVersion, OptimizationReport,
    )

logger = logging.getLogger(__name__)
console = Console()


class IterationReporter:
    """迭代过程详细报告器，使用 Rich 输出美观的控制台界面"""

    def __init__(self, task_id: str, task_definition: str,
                 input_count: int, max_iteration: int):
        self.task_id = task_id
        self.task_definition = task_definition
        self.input_count = input_count
        self.max_iteration = max_iteration
        self._round_start_time: float = 0
        self._step_start_time: float = 0

    # ==================== 轮次级别 ====================

    def print_header(self):
        console.print()
        console.print(Rule(f"[bold cyan] 多Agent Prompt自动优化系统 [/bold cyan]", style="cyan"))
        console.print(Panel(
            f"[bold]任务ID:[/bold] {self.task_id}\n"
            f"[bold]任务定义:[/bold] {self.task_definition[:100]}{'...' if len(self.task_definition) > 100 else ''}\n"
            f"[bold]输入数据:[/bold] {self.input_count} 条\n"
            f"[bold]最大轮次:[/bold] {self.max_iteration}",
            title="[bold]优化任务概览[/bold]",
            border_style="cyan",
        ))

    def print_round_start(self, round_num: int, prompt_version: str, is_optimization_round: bool):
        self._round_start_time = time.time()
        action = "Agent C 优化 + 内循环测试" if is_optimization_round else "初始Prompt 内循环测试"
        console.print()
        console.print(Rule(f"[bold yellow] 第 {round_num}/{self.max_iteration} 轮迭代 [/bold yellow]", style="yellow"))
        console.print(f"  [dim]当前版本: {prompt_version}  |  动作: {action}[/dim]")

    def print_round_end(self, round_num: int, result: "IterationResult",
                        score_change: float, prev_best: float):
        elapsed = time.time() - self._round_start_time
        change_color = "green" if score_change >= 0 else "red"
        change_sign = "+" if score_change >= 0 else ""

        # 找出胜出原因
        best = result.best_candidate_id
        scores = result.candidate_scores
        is_best_new = best != (f"v{round_num}.0")

        console.print()
        console.print(Panel(
            f"[bold green]本轮最优:[/bold green] {best}\n"
            f"[bold]加权均分:[/bold] {result.weighted_avg_score:.1f}  "
            f"[{change_color}]{change_sign}{score_change:.1f}[/{change_color}]  "
            f"(历史最佳: {prev_best:.1f})\n"
            f"[bold]本轮耗时:[/bold] {elapsed:.1f}s  |  "
            f"生成异常率: {result.generation_exception_rate:.0%}  |  "
            f"评估异常率: {result.evaluation_exception_rate:.0%}",
            title=f"[bold]第 {round_num} 轮结果[/bold]",
            border_style="green",
        ))

    # ==================== Agent C 输出 ====================

    def print_optimizer_analysis(self, optimizer_output: "OptimizerOutput"):
        console.print()
        console.print("[bold magenta][Agent C] 根因分析[/bold magenta]")
        analysis = optimizer_output.root_cause_analysis
        if analysis:
            console.print(Panel(analysis[:500], border_style="magenta", padding=(0, 2)))
        else:
            console.print("  [dim]（无分析结果）[/dim]")

    def print_candidates(self, candidates: list["PromptVersion"],
                         optimizer_output: "OptimizerOutput"):
        console.print()
        console.print("[bold magenta][Agent C] 生成的候选Prompt[/bold magenta]")

        table = Table(show_header=True, header_style="bold magenta", border_style="magenta")
        table.add_column("候选版本", style="cyan", width=12)
        table.add_column("优化策略", width=18)
        table.add_column("目标错误", width=30)
        table.add_column("优化说明", max_width=50)

        cand_map = {}
        if optimizer_output.prompt_candidates:
            for c in optimizer_output.prompt_candidates:
                cand_map[c.candidate_id] = c

        for i, cand in enumerate(candidates):
            oc = None
            # 匹配候选信息
            for c in optimizer_output.prompt_candidates:
                if c.candidate_id == f"candidate_{i+1}" or c.candidate_id in cand.version:
                    oc = c
                    break

            strategy = oc.optimization_strategy if oc else "-"
            target = oc.target_errors[:30] if oc else "-"
            explanation = oc.optimization_explanation[:60] if oc else "-"
            if len(oc.optimization_explanation) > 60 if oc else False:
                explanation += "..."

            table.add_row(cand.version, strategy, target, explanation)

        console.print(table)

    # ==================== 内循环输出 ====================

    def print_inner_loop_start(self, candidate_version: str):
        self._step_start_time = time.time()
        console.print()
        console.print(f"[bold blue]  [Agent A+B] 测试候选: {candidate_version}[/bold blue]")

    def print_generation_result(self, input_id: str, status: str, content_len: int = 0,
                                 exception_info: str = ""):
        if status == "success":
            console.print(f"    [green]OK[/green]  {input_id}  生成 {content_len} 字符")
        else:
            console.print(f"    [red]ERR[/red] {input_id}  {exception_info}")

    def print_evaluation_result(self, input_id: str, score: float,
                                 dimension_scores: list, critiques: list):
        # 分数颜色
        if score >= 80:
            score_style = "bold green"
        elif score >= 60:
            score_style = "bold yellow"
        else:
            score_style = "bold red"

        line = f"    [{score_style}]{score:.1f}[/{score_style}]  {input_id}"

        # 维度分数摘要
        dim_parts = []
        for ds in dimension_scores[:3]:
            dim_parts.append(f"{ds.dimension_name[:4]}={ds.score:.0f}")
        if dim_parts:
            line += f"  [dim]({' | '.join(dim_parts)})[/dim]"

        console.print(line)

        # 显示扣分详情
        for c in critiques:
            if c.deduction_value >= 3:
                console.print(f"      [dim red]-{c.deduction_value:.0f} [{c.error_type}] "
                              f"{c.optimization_direction[:50]}[/dim red]")

    def print_candidate_summary(self, version: str, scores: list[float],
                                 gen_ok: int, gen_total: int):
        elapsed = time.time() - self._step_start_time
        avg = sum(scores) / len(scores) if scores else 0
        mn = min(scores) if scores else 0
        mx = max(scores) if scores else 0

        console.print(f"    [dim]完成: {gen_ok}/{gen_total}  "
                      f"均分={avg:.1f}  最低={mn:.1f}  最高={mx:.1f}  "
                      f"耗时={elapsed:.1f}s[/dim]")

    # ==================== 滚动验证 ====================

    def print_rolling_val_start(self, val_count: int, val_ids: list[str]):
        console.print()
        console.print(f"[bold blue]  [Rolling Val] 滚动验证 ({val_count}条未见数据)[/bold blue]")
        console.print(f"    [dim]Val IDs: {', '.join(val_ids)}[/dim]")

    def print_rolling_val_result(self, input_id: str, score: float,
                                  exception: str = ""):
        if exception:
            console.print(f"    [red]ERR[/red] {input_id}  {exception}")
        else:
            score_style = "green" if score >= 80 else ("yellow" if score >= 60 else "red")
            console.print(f"    [{score_style}]{score:.1f}[/{score_style}]  {input_id}")

    def print_rolling_val_summary(self, val_avg: float, train_avg: float,
                                   gap: float):
        # 过拟合风险判定
        if gap > 10:
            risk = "[bold red]过拟合风险: 高[/bold red]"
        elif gap > 5:
            risk = "[yellow]过拟合风险: 中[/yellow]"
        else:
            risk = "[green]过拟合风险: 低[/green]"

        gap_color = "red" if gap > 5 else ("yellow" if gap > 2 else "green")

        console.print()
        console.print(Panel(
            f"[bold]Val 均分:[/bold] {val_avg:.1f}  |  "
            f"[bold]Train 均分:[/bold] {train_avg:.1f}  |  "
            f"[bold]Gap:[/bold] [{gap_color}]{gap:+.1f}[/{gap_color}]\n"
            f"{risk}",
            title="[bold]滚动验证结果[/bold]",
            border_style="blue",
        ))

    def print_resampling_info(self, train_ids: list[str], val_ids: list[str],
                               round_num: int):
        console.print(f"    [dim]数据划分: Train={len(train_ids)}条 "
                      f"[{', '.join(train_ids)}] | "
                      f"Val={len(val_ids)}条 "
                      f"[{', '.join(val_ids)}][/dim]")

    # ==================== 聚合排名 ====================

    def print_ranking(self, result: "IterationResult"):
        console.print()
        console.print("[bold yellow]候选Prompt排名[/bold yellow]")

        table = Table(show_header=True, header_style="bold yellow", border_style="yellow")
        table.add_column("排名", width=4)
        table.add_column("版本", style="cyan", width=12)
        table.add_column("加权均分", justify="right", width=10)
        table.add_column("分数方差", justify="right", width=10)
        table.add_column("边界通过率", justify="right", width=12)
        table.add_column("状态", width=8)

        # 按分数排序
        ranked = sorted(result.candidate_scores.items(), key=lambda x: -x[1])
        for rank, (ver, score) in enumerate(ranked, 1):
            variance = result.candidate_score_variance.get(ver, 0)
            boundary = result.candidate_boundary_pass_rate.get(ver, 0)
            is_best = ver == result.best_candidate_id

            score_str = f"{score:.1f}"
            if is_best:
                score_str = f"[bold green]{score_str}[/bold green]"
            elif rank == len(ranked):
                score_str = f"[dim]{score_str}[/dim]"

            status = "[bold green]WIN[/bold green]" if is_best else ""

            table.add_row(str(rank), ver, score_str, f"{variance:.1f}", f"{boundary:.0f}%", status)

        console.print(table)

    # ==================== 高频错误分布 ====================

    def print_error_distribution(self, result: "IterationResult"):
        from collections import Counter

        error_counter = Counter()
        for ev in result.all_evaluation_results:
            if ev.evaluation_status == "success":
                for c in ev.structured_critique:
                    error_counter[c.error_type] += c.deduction_value

        if not error_counter:
            console.print("  [dim green]本轮无显著扣分项[/dim green]")
            return

        console.print()
        console.print("[bold red]高频错误分布（按扣分权重排序）[/bold red]")

        table = Table(show_header=True, header_style="bold red", border_style="red")
        table.add_column("排名", width=4)
        table.add_column("错误类型", width=20)
        table.add_column("累计扣分权重", justify="right", width=14)
        table.add_column("严重程度", width=10)

        for rank, (err_type, weight) in enumerate(error_counter.most_common(6), 1):
            if weight >= 15:
                severity = "[bold red]高[/bold red]"
            elif weight >= 5:
                severity = "[yellow]中[/yellow]"
            else:
                severity = "[dim]低[/dim]"

            table.add_row(str(rank), err_type, f"{weight:.1f}", severity)

        console.print(table)

    # ==================== 分数走势 ====================

    def print_score_trend(self, progression: list[float], current_round: int):
        if len(progression) < 2:
            return

        console.print()
        parts = []
        for i, s in enumerate(progression):
            if i == len(progression) - 1:
                parts.append(f"[bold green]{s:.1f}[/bold green]")
            elif i > 0 and s > progression[i-1]:
                parts.append(f"[green]{s:.1f}[/green]")
            elif i > 0 and s < progression[i-1]:
                parts.append(f"[red]{s:.1f}[/red]")
            else:
                parts.append(f"{s:.1f}")

        trend = " -> ".join(parts)
        console.print(f"  [bold]分数走势:[/bold] {trend}")

        # 简易ASCII走势图
        self._print_ascii_chart(progression)

    def _print_ascii_chart(self, scores: list[float]):
        """简易ASCII分数走势图"""
        if len(scores) < 2:
            return

        min_s = min(scores) - 5
        max_s = max(scores) + 5
        height = 5
        width = min(len(scores) * 3, 60)

        if max_s == min_s:
            max_s = min_s + 10

        lines = []
        for row in range(height, -1, -1):
            threshold = min_s + (max_s - min_s) * row / height
            line = ""
            for s in scores:
                col = len(scores) > 1 and scores.index(s)
                pos = int((s - min_s) / (max_s - min_s) * (height))
                if pos == row:
                    line += " * "
                elif row == height:
                    line += "---"
                elif row == 0:
                    line += "---"
                else:
                    line += "   "
            label = f"{threshold:5.1f} |"
            lines.append(f"[dim]{label}{line}[/dim]")

        # X轴
        x_axis = "      " + "-" * (len(scores) * 3)
        lines.append(f"[dim]{x_axis}[/dim]")
        rounds = "       " + "  ".join(f"R{i+1}" for i in range(len(scores)))
        lines.append(f"[dim]{rounds}[/dim]")

        console.print()
        for line in lines:
            console.print(line)

    # ==================== 维度分项对比 ====================

    def print_dimension_comparison(self, result: "IterationResult",
                                    prev_result: Optional["IterationResult"] = None):
        from collections import defaultdict

        # 汇总各维度均分
        dim_scores = defaultdict(list)
        for ev in result.all_evaluation_results:
            if ev.evaluation_status == "success":
                for ds in ev.dimension_scores:
                    dim_scores[ds.dimension_name].append(ds.score)

        if not dim_scores:
            return

        prev_dim = defaultdict(list)
        if prev_result:
            for ev in prev_result.all_evaluation_results:
                if ev.evaluation_status == "success":
                    for ds in ev.dimension_scores:
                        prev_dim[ds.dimension_name].append(ds.score)

        console.print()
        console.print("[bold cyan]各维度均分对比[/bold cyan]")

        table = Table(show_header=True, header_style="bold cyan", border_style="cyan")
        table.add_column("评估维度", width=16)
        table.add_column("本轮均分", justify="right", width=10)
        if prev_dim:
            table.add_column("上轮均分", justify="right", width=10)
            table.add_column("变化", justify="right", width=8)

        for dim_name, scores in dim_scores.items():
            avg = sum(scores) / len(scores)
            avg_str = f"{avg:.1f}"

            if prev_dim and dim_name in prev_dim:
                prev_avg = sum(prev_dim[dim_name]) / len(prev_dim[dim_name])
                prev_str = f"{prev_avg:.1f}"
                diff = avg - prev_avg
                if diff > 0:
                    diff_str = f"[green]+{diff:.1f}[/green]"
                elif diff < 0:
                    diff_str = f"[red]{diff:.1f}[/red]"
                else:
                    diff_str = "[dim]0.0[/dim]"
                table.add_row(dim_name, avg_str, prev_str, diff_str)
            else:
                table.add_row(dim_name, avg_str)

        console.print(table)

    # ==================== 停止与归档 ====================

    def print_stop_reason(self, reason, report: "OptimizationReport"):
        console.print()
        reason_texts = {
            "max_iteration_reached": "达到最大迭代轮数",
            "score_plateau": "分数收敛停滞（连续2轮提升不足2分）",
            "target_score_reached": "达到目标分数",
            "ability_degradation": "连续2轮能力退化",
            "no_significant_errors": "无显著扣分项（所有错误扣分<5）",
            "circuit_break_triggered": "触发异常熔断",
        }
        reason_text = reason_texts.get(reason.value, reason.value)

        console.print(Panel(
            f"[bold]{reason_text}[/bold]",
            title="[bold red]迭代终止[/bold red]",
            border_style="red",
        ))

    def print_final_report(self, report: "OptimizationReport"):
        console.print()
        console.print(Rule("[bold cyan] 最终优化报告 [/bold cyan]", style="cyan"))

        # 分数走势
        self.print_score_trend(report.score_progression, report.total_iterations)

        # 最终结果面板
        console.print(Panel(
            f"[bold]最优版本:[/bold]     {report.best_prompt_version}\n"
            f"[bold]最优加权均分:[/bold] {report.best_weighted_avg_score:.2f}\n"
            f"[bold]总迭代轮数:[/bold]   {report.total_iterations}\n"
            f"[bold]停止原因:[/bold]     {report.stop_reason.value}",
            title="[bold green]优化结果[/bold green]",
            border_style="green",
        ))

        # 最优Prompt预览
        console.print()
        console.print("[bold]最优Prompt内容:[/bold]")
        prompt_text = report.best_prompt.build_prompt_text()
        # 截取每个模块的关键内容
        for module_name in ["role", "task", "constraints", "evaluation", "few_shot", "format"]:
            content = getattr(report.best_prompt, module_name, "")
            if content:
                preview = content[:120] + "..." if len(content) > 120 else content
                console.print(f"  [cyan]{module_name.upper():12s}[/cyan] {preview}")

        console.print(Rule(style="cyan"))

    def print_validation_result(self, validation_result):
        """打印验证集对比结果"""
        from rich.table import Table

        console.print()
        console.print(Rule("[bold cyan] 验证集优化前后对比 [/bold cyan]", style="cyan"))

        vr = validation_result

        # 汇总面板
        improvement_color = "green" if vr.score_improvement > 0 else ("red" if vr.score_improvement < 0 else "yellow")
        console.print(Panel(
            f"[bold]基线Prompt:[/bold] {vr.baseline_prompt_version}\n"
            f"[bold]优化Prompt:[/bold] {vr.optimized_prompt_version}\n"
            f"[bold]验证数据量:[/bold] {vr.validation_count}\n"
            f"[bold]基线均分:[/bold]   {vr.baseline_avg_score:.1f}\n"
            f"[bold]优化均分:[/bold]   {vr.optimized_avg_score:.1f}\n"
            f"[bold]分数提升:[/bold]   [{improvement_color}]{vr.score_improvement:+.1f}[/{improvement_color}]\n"
            f"[bold]提升/下降/持平:[/bold] [green]{vr.improved_count}[/green] / "
            f"[red]{vr.declined_count}[/red] / {vr.unchanged_count}",
            title="[bold]验证集对比总览[/bold]",
            border_style="cyan",
        ))

        # 逐条对比表格
        table = Table(show_header=True, header_style="bold cyan", border_style="cyan")
        table.add_column("Input ID", width=12)
        table.add_column("类型", width=8)
        table.add_column("基线分数", justify="right", width=10)
        table.add_column("优化分数", justify="right", width=10)
        table.add_column("变化", justify="right", width=10)
        table.add_column("状态", width=10)

        for item in vr.items:
            if item.score_change > 1:
                change_str = f"[green]+{item.score_change:.1f}[/green]"
                status = "[green]UP[/green]"
            elif item.score_change < -1:
                change_str = f"[red]{item.score_change:.1f}[/red]"
                status = "[red]DOWN[/red]"
            else:
                change_str = f"[dim]{item.score_change:+.1f}[/dim]"
                status = "[dim]--[/dim]"

            if item.generation_exception:
                status = f"[yellow]ERR[/yellow]"

            table.add_row(
                item.input_id,
                item.sample_type,
                f"{item.baseline_score:.1f}",
                f"{item.optimized_score:.1f}",
                change_str,
                status,
            )

        console.print(table)

        # 维度均分对比
        dim_table = Table(show_header=True, header_style="bold cyan", border_style="cyan")
        dim_table.add_column("评估维度", width=16)
        dim_table.add_column("基线均分", justify="right", width=10)
        dim_table.add_column("优化均分", justify="right", width=10)
        dim_table.add_column("变化", justify="right", width=10)

        all_dim_names = set()
        for item in vr.items:
            for ds in item.baseline_dimension_scores:
                all_dim_names.add(ds.dimension_name)
            for ds in item.optimized_dimension_scores:
                all_dim_names.add(ds.dimension_name)

        for dim_name in sorted(all_dim_names):
            base_scores = [ds.score for item in vr.items for ds in item.baseline_dimension_scores
                           if ds.dimension_name == dim_name]
            opt_scores = [ds.score for item in vr.items for ds in item.optimized_dimension_scores
                          if ds.dimension_name == dim_name]
            base_avg = sum(base_scores) / len(base_scores) if base_scores else 0
            opt_avg = sum(opt_scores) / len(opt_scores) if opt_scores else 0
            diff = opt_avg - base_avg
            diff_str = f"[green]+{diff:.1f}[/green]" if diff > 0 else (f"[red]{diff:.1f}[/red]" if diff < 0 else f"[dim]{diff:.1f}[/dim]")
            dim_table.add_row(dim_name, f"{base_avg:.1f}", f"{opt_avg:.1f}", diff_str)

        if all_dim_names:
            console.print()
            console.print("[bold]维度均分对比[/bold]")
            console.print(dim_table)

        console.print(Rule(style="cyan"))

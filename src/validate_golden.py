"""
Golden Output 合规性审计

复用 EvaluatorAgent 的完整评价链路（同一 system prompt、同一 JSON schema、
同一解析逻辑、同一加权计算），唯一区别是不提供黄金输出作为参考，
让 LLM 纯粹基于 Rubric 评分规则独立评估 golden_output 的质量。

使用方法:
    python -m src.main --config data/samples/jinlang_config.json --validate-golden
    python -m src.main --config data/samples/jinlang_config.json --validate-golden --min-score 80
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

from src.agents.evaluator import EvaluatorAgent
from src.config.settings import settings
from src.schemas.common import (
    EvaluatorInput,
    InputData,
    RubricConfig,
    RubricDimension,
    SampleType,
)
from src.utils.llm_client import LLMClient

load_dotenv()

console = Console()


def parse_config(config_path: str) -> tuple:
    """解析配置文件，返回审计所需数据。"""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    task_id = raw["task_id"]
    task_definition = raw["task_definition"]

    # 解析 rubric
    dims = [
        RubricDimension(
            dimension_name=d["dimension_name"],
            weight=d["weight"],
            full_score=d.get("full_score", 100),
            scoring_rules=d["scoring_rules"],
        )
        for d in raw["rubric_config"]["dimensions"]
    ]
    rubric_config = RubricConfig(
        dimensions=dims,
        critique_requirements=raw["rubric_config"].get("critique_requirements", ""),
    )

    # 解析 input_data（train + val）
    all_inputs: list[InputData] = []
    for item in raw.get("input_data", []):
        all_inputs.append(InputData(
            input_id=item["input_id"],
            input_content=item["input_content"],
            sample_type=SampleType(item.get("sample_type", "normal")),
            golden_output=item.get("golden_output", ""),
        ))
    for item in raw.get("validation_data", []):
        all_inputs.append(InputData(
            input_id=item["input_id"],
            input_content=item["input_content"],
            sample_type=SampleType(item.get("sample_type", "normal")),
            golden_output=item.get("golden_output", ""),
        ))

    return task_id, task_definition, rubric_config, all_inputs


def validate_golden(
    config_path: str,
    min_score: float = 80.0,
) -> bool:
    """
    用 EvaluatorAgent 对每条 golden_output 进行无黄金输出的独立评估。
    返回 True 表示所有 case 均达标，False 表示存在不达标。
    """
    task_id, task_definition, rubric_config, all_inputs = parse_config(config_path)

    console.print()
    console.print(Rule(
        f"[bold cyan] Golden Output Rubric 合规性审计 [/bold cyan]  "
        f"(最低达标分: {min_score:.0f})",
        style="cyan",
    ))
    console.print(f"  配置文件: {config_path}")
    console.print(f"  任务ID:   {task_id}")
    console.print(f"  审计Case数: {len(all_inputs)} (train + val)")
    console.print(f"  评分维度: {', '.join(d.dimension_name for d in rubric_config.dimensions)}")
    console.print()

    llm = LLMClient()
    evaluator = EvaluatorAgent(llm)

    results = []

    for idx, data_item in enumerate(all_inputs, 1):
        case_label = data_item.input_id
        is_val = case_label.startswith("val_")
        prefix = "[dim]VAL[/dim]" if is_val else ""

        console.print(
            f"  [{idx}/{len(all_inputs)}] 审计 {prefix}[bold]{case_label}[/bold] "
            f"[{data_item.sample_type.value}]...",
            end=" ",
        )

        # 构建 EvaluatorInput：golden_output 作为 actual_output，golden_output 留空
        eval_input = EvaluatorInput(
            task_id=task_id,
            input_id=data_item.input_id,
            prompt_version="golden_audit",
            task_definition=task_definition,
            input_content=data_item.input_content,
            golden_output="",  # 不提供黄金输出
            actual_output=data_item.golden_output,  # golden_output 作为被评估对象
            rubric_config=rubric_config,
        )

        t0 = time.time()
        eval_output = evaluator.evaluate_no_golden(eval_input)
        elapsed = time.time() - t0

        if eval_output.evaluation_status == "success":
            score = eval_output.overall_score
            score_color = "green" if score >= min_score else ("yellow" if score >= 60 else "red")
            console.print(f"[{score_color}]{score:.1f}[/{score_color}]  ({elapsed:.1f}s)")
            results.append({
                "input_id": case_label,
                "sample_type": data_item.sample_type.value,
                "is_validation": is_val,
                "overall_score": score,
                "dimension_scores": [
                    {
                        "name": ds.dimension_name,
                        "score": ds.score,
                        "full_score": ds.full_score,
                        "reason": ds.deduction_reason,
                    }
                    for ds in eval_output.dimension_scores
                ],
                "critiques": [
                    {
                        "site": c.error_site,
                        "type": c.error_type,
                        "deduction": c.deduction_value,
                        "error_content": c.error_content,
                        "rubric_reference": c.golden_standard,  # 此处存的是 rubric 规则引用
                        "direction": c.optimization_direction,
                    }
                    for c in eval_output.structured_critique
                ],
                "status": "success",
            })
        else:
            console.print(f"[red]异常[/red]  {eval_output.exception_info}")
            results.append({
                "input_id": case_label,
                "sample_type": data_item.sample_type.value,
                "is_validation": is_val,
                "overall_score": 0.0,
                "dimension_scores": [],
                "critiques": [],
                "status": eval_output.exception_info,
            })

    # === 汇总报告 ===
    console.print()
    console.print(Rule("[bold] 审计结果汇总 [/bold]"))

    # 1. 各 Case 总分表
    table = Table(title="各 Case Rubric 审计得分")
    table.add_column("Case ID", style="bold")
    table.add_column("类型", justify="center")
    table.add_column("加权总分", justify="right")
    for dim in rubric_config.dimensions:
        table.add_column(dim.dimension_name[:4], justify="right")
    table.add_column("状态", justify="center")

    passing = 0
    failing = 0
    errors = 0
    total_weighted = 0.0
    valid_count = 0

    for r in results:
        if r["status"] != "success":
            errors += 1
            table.add_row(
                r["input_id"], r["sample_type"], "-",
                *["-" for _ in rubric_config.dimensions],
                "[red]异常[/red]",
            )
            continue

        score = r["overall_score"]
        total_weighted += score
        valid_count += 1

        passed = score >= min_score
        if passed:
            passing += 1
        else:
            failing += 1

        score_style = "green" if passed else "red"
        dim_cells = []
        for dim in rubric_config.dimensions:
            dim_score = next(
                (ds["score"] for ds in r["dimension_scores"] if ds["name"] == dim.dimension_name),
                0,
            )
            dim_color = "green" if dim_score >= 80 else ("yellow" if dim_score >= 60 else "red")
            dim_cells.append(f"[{dim_color}]{dim_score:.0f}[/{dim_color}]")

        table.add_row(
            r["input_id"],
            r["sample_type"],
            f"[{score_style}]{score:.1f}[/{score_style}]",
            *dim_cells,
            "[green]达标[/green]" if passed else "[red]不达标[/red]",
        )

    console.print(table)

    # 2. 均分
    avg_score = total_weighted / valid_count if valid_count > 0 else 0
    console.print()
    console.print(
        f"  [bold]均分: {avg_score:.1f}[/bold]  |  "
        f"[green]达标: {passing}[/green]  |  "
        f"[red]不达标: {failing}[/red]  |  "
        f"[yellow]异常: {errors}[/yellow]"
    )

    # 3. 不达标 Case 的详细 critique
    if failing > 0:
        console.print()
        console.print(Rule("[bold red] 不达标 Case 扣分详情 [/bold red]"))
        for r in results:
            if r["status"] != "success" or r["overall_score"] >= min_score:
                continue
            console.print(f"\n  [bold red]{r['input_id']}[/bold red] (总分 {r['overall_score']:.1f}):")
            # 维度扣分原因
            for ds in r["dimension_scores"]:
                if ds["score"] < 100:
                    console.print(f"    [{ds['name']}] {ds['score']:.0f}分 — {ds['reason'][:120]}")
            # 具体 critique 条目
            for c in r["critiques"]:
                console.print(
                    f"      [{c['type']}] 扣{c['deduction']:.0f}分  "
                    f"位点: {c['site'][:50]}"
                )
                if c["rubric_reference"]:
                    console.print(f"      规则: {c['rubric_reference'][:100]}")
                if c["direction"]:
                    console.print(f"      建议: {c['direction'][:100]}")

    # 4. 维度均分分析 + 高频错误类型统计
    console.print()
    console.print(Rule("[bold] 维度均分 & 高频错误类型 [/bold]"))

    dim_table = Table()
    dim_table.add_column("维度", style="bold")
    dim_table.add_column("权重", justify="center")
    dim_table.add_column("均分", justify="right")
    dim_table.add_column("最低分", justify="right")
    dim_table.add_column("高频错误", style="dim")
    dim_table.add_column("风险", justify="center")

    for dim in rubric_config.dimensions:
        scores = [
            ds["score"]
            for r in results
            if r["status"] == "success"
            for ds in r["dimension_scores"]
            if ds["name"] == dim.dimension_name
        ]
        if not scores:
            dim_table.add_row(dim.dimension_name, f"{dim.weight:.0%}", "-", "-", "-")
            continue
        avg = sum(scores) / len(scores)
        min_s = min(scores)

        # 统计该维度的高频 error_type
        error_counts: dict[str, int] = {}
        for r in results:
            if r["status"] != "success":
                continue
            for c in r["critiques"]:
                # 根据 critique 的 error_site 粗略关联维度
                error_counts[c["type"]] = error_counts.get(c["type"], 0) + 1

        # 该维度的具体 critique
        dim_errors: dict[str, int] = {}
        for r in results:
            if r["status"] != "success":
                continue
            for c in r["critiques"]:
                # critique 没有直接关联维度，通过 dimension_scores 的 deduction_reason 间接关联
                pass
        top_errors = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:2]
        top_errors_str = ", ".join(f"{t}({cnt})" for t, cnt in top_errors) if top_errors else "-"

        if avg >= 85:
            risk = "[green]低[/green]"
        elif avg >= 70:
            risk = "[yellow]中[/yellow]"
        else:
            risk = "[red]高[/red]"
        dim_table.add_row(
            dim.dimension_name,
            f"{dim.weight:.0%}",
            f"{avg:.1f}",
            f"{min_s:.0f}",
            top_errors_str,
            risk,
        )
    console.print(dim_table)

    # 5. 保存 JSON 结果
    output_dir = Path("output") / task_id
    output_dir.mkdir(parents=True, exist_ok=True)
    result_file = output_dir / "golden_validation.json"
    result_file.write_text(
        json.dumps({
            "validation_type": "rubric_independent_audit",
            "config_path": config_path,
            "min_score_threshold": min_score,
            "avg_score": round(avg_score, 2),
            "passing_count": passing,
            "failing_count": failing,
            "error_count": errors,
            "total_count": len(results),
            "all_passing": (failing == 0 and errors == 0),
            "cases": results,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(f"\n  审计结果已保存: {result_file}")

    # 6. 结论
    all_ok = failing == 0 and errors == 0
    console.print()
    if all_ok:
        console.print(
            f"  [bold green]>>> 所有 Golden Output 均通过 Rubric 合规审计（>= {min_score:.0f}分），可以开始优化流程[/bold green]"
        )
    else:
        console.print(
            f"  [bold red]>>> {failing} 条 Golden Output 未通过 Rubric 合规审计（< {min_score:.0f}分）[/bold red]"
        )
        console.print(
            "  [bold yellow]建议：查看上方不达标 Case 的扣分详情，"
            "针对性补充 golden_output 中缺失的内容，或调整 rubric 中不切实际的要求[/bold yellow]"
        )

    return all_ok


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Golden Output Rubric 合规性审计")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument(
        "--min-score", type=float, default=80.0,
        help="最低达标分（默认 80.0）",
    )
    args = parser.parse_args()
    ok = validate_golden(args.config, args.min_score)
    sys.exit(0 if ok else 1)

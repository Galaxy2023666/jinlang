"""
多Agent Prompt自动优化系统 - 主入口

使用方法:
    python -m src.main --config data/samples/example_config.json

    或直接修改下方配置后运行:
    python -m src.main
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.schemas.common import InputData, PromptModules, RubricConfig, RubricDimension, SampleType
from src.scheduler.outer_loop import OuterLoopScheduler
from src.utils.logger import setup_logger

load_dotenv()


def load_example_config() -> dict:
    """加载示例配置"""
    config_path = Path("data/samples/example_config.json")
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return get_default_config()


def get_default_config() -> dict:
    """获取默认配置（文本分类示例任务）"""
    return {
        "task_id": "text_classification_demo",
        "task_definition": "对给定的用户评论进行情感分类，输出正面、负面或中性三个类别之一，并给出分类理由。",
        "initial_prompt": {
            "role": "你是一个专业的文本情感分析助手。",
            "task": "对用户评论进行情感分类。",
            "constraints": "必须从正面、负面、中性三个类别中选择一个。",
            "evaluation": "分类准确、理由充分。",
            "few_shot": "",
            "format": "请以JSON格式输出：{\"sentiment\": \"正面/负面/中性\", \"reason\": \"分类理由\"}",
        },
        "rubric_config": {
            "dimensions": [
                {
                    "dimension_name": "分类准确性",
                    "weight": 0.4,
                    "full_score": 100,
                    "scoring_rules": "分类结果与黄金标准一致得100分，不一致得0分",
                },
                {
                    "dimension_name": "理由充分性",
                    "weight": 0.3,
                    "full_score": 100,
                    "scoring_rules": "理由清晰、有逻辑依据得80-100分；理由模糊得40-79分；无理由得0-39分",
                },
                {
                    "dimension_name": "格式规范性",
                    "weight": 0.2,
                    "full_score": 100,
                    "scoring_rules": "严格JSON格式、字段完整得100分；格式有小问题得60-89分；格式严重错误得0-59分",
                },
                {
                    "dimension_name": "输出简洁性",
                    "weight": 0.1,
                    "full_score": 100,
                    "scoring_rules": "无冗余信息得80-100分；有少量冗余得50-79分；大量冗余得0-49分",
                },
            ],
            "critique_requirements": "每个扣分项必须对应具体的生成内容片段和黄金标准对照片段",
        },
        "input_data": [
            {
                "input_id": "case_001",
                "input_content": "这个产品太好了，用起来非常舒服，强烈推荐给大家！",
                "sample_type": "normal",
                "golden_output": "{\"sentiment\": \"正面\", \"reason\": \"用户表达了高度满意，使用了'太好了'、'非常舒服'、'强烈推荐'等正面词汇。\"}",
            },
            {
                "input_id": "case_002",
                "input_content": "质量很差，用了一次就坏了，客服态度也不好，再也不买了。",
                "sample_type": "normal",
                "golden_output": "{\"sentiment\": \"负面\", \"reason\": \"用户表达了强烈不满，提到了质量问题、客服问题，并表示不会再次购买。\"}",
            },
            {
                "input_id": "case_003",
                "input_content": "收到了，外观和描述一致，就是物流慢了点。",
                "sample_type": "normal",
                "golden_output": "{\"sentiment\": \"中性\", \"reason\": \"用户评价比较客观，既认可了产品外观与描述一致，也指出了物流慢的问题，整体偏中性。\"}",
            },
            {
                "input_id": "case_004",
                "input_content": "虽然包装有点破损，但产品本身还不错，性价比挺高的。",
                "sample_type": "hard",
                "golden_output": "{\"sentiment\": \"中性\", \"reason\": \"用户同时提到了负面因素（包装破损）和正面因素（产品不错、性价比高），综合判断为中性偏正。\"}",
            },
            {
                "input_id": "case_005",
                "input_content": "无语，说好的三天到货，结果等了一周，东西也不怎么样。",
                "sample_type": "hard",
                "golden_output": "{\"sentiment\": \"负面\", \"reason\": \"用户明确表达了不满情绪，对物流时效和产品质量都提出了批评。\"}",
            },
        ],
    }


def parse_and_validate_config(raw_config: dict) -> tuple[str, str, PromptModules, list[InputData], RubricConfig, list[InputData]]:
    """解析并验证配置"""
    task_id = raw_config["task_id"]
    task_definition = raw_config["task_definition"]

    # 解析初始Prompt
    prompt_raw = raw_config["initial_prompt"]
    initial_prompt = PromptModules(
        role=prompt_raw["role"],
        task=prompt_raw["task"],
        constraints=prompt_raw["constraints"],
        evaluation=prompt_raw["evaluation"],
        few_shot=prompt_raw.get("few_shot", ""),
        format=prompt_raw["format"],
    )

    # 解析输入数据
    input_data_list = []
    for item in raw_config["input_data"]:
        input_data_list.append(InputData(
            input_id=item["input_id"],
            input_content=item["input_content"],
            sample_type=SampleType(item.get("sample_type", "normal")),
            golden_output=item.get("golden_output", ""),
        ))

    # 解析验证集数据（可选）
    validation_data_list = []
    for item in raw_config.get("validation_data", []):
        validation_data_list.append(InputData(
            input_id=item["input_id"],
            input_content=item["input_content"],
            sample_type=SampleType(item.get("sample_type", "normal")),
            golden_output=item.get("golden_output", ""),
        ))

    # 解析Rubric
    rubric_raw = raw_config["rubric_config"]
    dimensions = [
        RubricDimension(
            dimension_name=d["dimension_name"],
            weight=d["weight"],
            full_score=d.get("full_score", 100),
            scoring_rules=d["scoring_rules"],
        )
        for d in rubric_raw["dimensions"]
    ]
    rubric_config = RubricConfig(
        dimensions=dimensions,
        critique_requirements=rubric_raw.get("critique_requirements", ""),
    )

    return task_id, task_definition, initial_prompt, input_data_list, rubric_config, validation_data_list


def main():
    parser = argparse.ArgumentParser(description="多Agent Prompt自动优化系统")
    parser.add_argument("--config", type=str, default="", help="配置文件路径（JSON格式）")
    parser.add_argument(
        "--validate-golden", action="store_true",
        help="仅校验 golden_output 在当前评分矩阵下的得分，不运行优化流程",
    )
    parser.add_argument(
        "--min-score", type=float, default=80.0,
        help="golden_output 校验的最低达标分（默认 80.0，配合 --validate-golden 使用）",
    )
    args = parser.parse_args()

    # 加载配置
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"配置文件不存在: {config_path}")
            sys.exit(1)
        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = json.load(f)
    else:
        raw_config = get_default_config()

    # Golden Output 校验模式
    if args.validate_golden:
        from src.validate_golden import validate_golden
        ok = validate_golden(args.config, args.min_score)
        sys.exit(0 if ok else 1)

    # 解析出 task_id，用于日志文件和输出目录命名
    task_id = raw_config.get("task_id", "default")
    log_file = Path("output") / task_id / "run.log"

    # 初始化日志（配置 root logger，所有子模块统一输出到文件+控制台）
    logger = setup_logger(log_file=str(log_file))
    logger.info("多Agent Prompt自动优化系统启动")
    logger.info(f"日志文件: {log_file}")
    logger.info(f"任务配置: {args.config if args.config else '默认示例配置'}")

    # 解析配置
    try:
        task_id, task_definition, initial_prompt, input_data_list, rubric_config, validation_data_list = \
            parse_and_validate_config(raw_config)
    except (KeyError, ValueError) as e:
        logger.error(f"配置解析失败: {e}")
        sys.exit(1)

    # 校验Prompt模块完整性
    missing = initial_prompt.validate_completeness(required_only=False)
    if missing:
        logger.warning(f"初始Prompt模块不完整: {missing}")

    logger.info(f"任务ID: {task_id}")
    logger.info(f"任务定义: {task_definition[:100]}...")
    logger.info(f"输入数据量: {len(input_data_list)}")
    logger.info(f"验证集数据量: {len(validation_data_list)}")
    logger.info(f"评分维度: {len(rubric_config.dimensions)}")

    from src.config.settings import settings
    if settings.resampling.enabled:
        logger.info(f"动态重采样: 启用 (train_ratio={settings.resampling.train_ratio}, "
                     f"stratified={settings.resampling.stratified})")
    else:
        logger.info("动态重采样: 未启用（使用全部数据作为 Train）")

    # 创建调度器并运行
    scheduler = OuterLoopScheduler(
        task_id=task_id,
        task_definition=task_definition,
        initial_prompt=initial_prompt,
        input_data_list=input_data_list,
        rubric_config=rubric_config,
        validation_data_list=validation_data_list,
    )

    report = asyncio.run(scheduler.run())

    # 输出最终结果
    logger.info("\n" + "=" * 60)
    logger.info("最终优化结果:")
    logger.info(f"  最优版本: {report.best_prompt_version}")
    logger.info(f"  最优分数: {report.best_weighted_avg_score:.2f}")
    logger.info(f"  总迭代数: {report.total_iterations}")
    logger.info(f"  停止原因: {report.stop_reason.value}")


if __name__ == "__main__":
    main()

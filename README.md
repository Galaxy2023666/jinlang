# 多Agent Prompt自动优化系统

基于「APE + OPRO + TextGrad + DSPy」顶会论文理论，实现的三Agent协同Prompt自动优化框架。

## 系统架构

```
输入: 任务定义 + 黄金数据集 + 初始Prompt + 评分Rubric
                    ↓
        ┌─── 外循环调度器（管控大脑） ───┐
        │                                │
        │  ┌─── 内循环 ───────────────┐  │
        │  │ Agent A (Generator)      │  │
        │  │ → 批量任务执行           │  │
        │  │ Agent B (Evaluator)      │  │
        │  │ → 多维度量化评分         │  │
        │  │ → 结构化文本梯度(Critique)│  │
        │  └──────────────────────────┘  │
        │                                │
        │  Agent C (Meta-Optimizer)      │
        │ → 根因分析 + 模块化优化       │
        │ → 束搜索候选Prompt生成        │
        │ → 优胜劣汰                    │
        │                                │
        │  停止条件 / 异常熔断          │
        └────────────────────────────────┘
                    ↓
输出: 最佳Prompt + 迭代报告 + 分数走势
```

## 三个核心Agent

| Agent | 职责 | 核心特性 |
|-------|------|----------|
| **Agent A (Generator)** | 严格按照Prompt执行任务 | temperature=0、指数退避重试、异常分类记录 |
| **Agent B (Evaluator)** | 多维度量化评估 | TextGrad结构化Critique、JSON自动修复、加权总分 |
| **Agent C (Meta-Optimizer)** | Prompt模块化优化 | 根因分析、束搜索、8种优化策略、预筛选 |

## Prompt 6模块结构

所有Prompt统一拆分为6个可独立优化的模块：
1. **Role** - 角色定义
2. **Task** - 任务指令
3. **Constraints** - 约束规则
4. **Evaluation** - 评估标准
5. **Few-shot** - 少样本示例
6. **Format** - 输出格式

## 8种优化策略

| 策略 | 触发条件 |
|------|----------|
| 约束增强策略 | 约束缺失类、格式类错误 |
| 示例优化策略 | 逻辑类、示例误导类错误 |
| 角色对齐策略 | 语气类、身份不符类错误 |
| 指令重构策略 | 任务理解偏差类错误 |
| 梯度定向修正策略 | 连续2轮相同高频错误 |
| 结构标准化策略 | 输出格式混乱 |
| 评估标准对齐策略 | 不符合评估要求 |
| 最小化修改策略 | 分数提升<2分或能力退化 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置API密钥

```bash
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY
```

### 3. 运行示例

```bash
# 使用默认文本分类示例
python -m src.main

# 或指定配置文件
python -m src.main --config data/samples/qa_config.json
```

### 4. 查看结果

优化完成后，结果保存在 `output/<task_id>/` 目录下：
- `optimization_report.json` - 完整优化报告
- `best_prompt.txt` - 最优Prompt
- `score_progression.json` - 分数走势

## 自定义配置

参考 `data/samples/example_config.json` 创建自定义配置：

```json
{
  "task_id": "your_task",
  "task_definition": "你的任务描述",
  "initial_prompt": {
    "role": "...",
    "task": "...",
    "constraints": "...",
    "evaluation": "...",
    "few_shot": "...",
    "format": "..."
  },
  "rubric_config": {
    "dimensions": [...]
  },
  "input_data": [...]
}
```

输入数据每条包含：
- `input_id` - 唯一标识
- `input_content` - 输入内容
- `sample_type` - `normal`/`hard`/`boundary`（困难case权重2倍）
- `golden_output` - 黄金标准输出

## 停止条件（满足任一即终止）

1. 达到最大迭代轮数（默认10轮）
2. 连续2轮分数提升不超过阈值（默认2分）
3. 加权平均分达到目标值（默认95分）
4. 连续2轮能力退化
5. 无扣分值≥5分的显著错误
6. 异常熔断（评估异常率>10% 或 生成异常率>15%）

## 项目结构

```
jinlang/
├── src/
│   ├── config/settings.py      # 全局配置
│   ├── schemas/common.py       # 所有Pydantic Schema
│   ├── agents/
│   │   ├── generator.py        # Agent A 生成器
│   │   ├── evaluator.py        # Agent B 评估器
│   │   └── optimizer.py        # Agent C 元优化器
│   ├── scheduler/outer_loop.py # 外循环调度器
│   ├── strategies/             # 8种优化策略
│   ├── utils/
│   │   ├── llm_client.py       # LLM客户端（重试/JSON修复）
│   │   ├── prompt_builder.py   # Prompt模板构建
│   │   └── logger.py           # 日志工具
│   └── main.py                 # 主入口
├── data/samples/               # 示例配置
├── output/                     # 优化结果输出
└── requirements.txt
```

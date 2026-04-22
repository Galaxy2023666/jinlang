from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime

from src.schemas.common import (
    ExceptionInfo,
    ExceptionType,
    GenerationStatus,
    GeneratorInput,
    GeneratorOutput,
)
from src.utils.llm_client import AsyncLLMClient, LLMClient, LLMError, preprocess_generation_output
from src.utils.prompt_builder import GENERATOR_SYSTEM_PROMPT, build_generator_user_prompt

logger = logging.getLogger(__name__)


class GeneratorAgent:
    """
    Agent A: The Generator（生成器）

    核心职责：严格按照当前版本Prompt执行任务，保证生成稳定性与一致性。
    - 生成前校验Prompt模块完整性
    - temperature=0 确保可复现
    - 指数退避重试（2s/4s/8s，最多3次）
    - 异常分类记录
    - 生成后标准化预处理
    """

    def __init__(self, llm_client: LLMClient, async_llm_client: AsyncLLMClient | None = None):
        self.llm = llm_client
        self.async_llm = async_llm_client

    def generate(self, input_data: GeneratorInput) -> GeneratorOutput:
        """执行单次生成任务"""
        start_time = time.time()

        # 1. 生成前校验：Prompt 6模块完整性
        missing_modules = input_data.prompt_content.validate_completeness()
        if missing_modules:
            logger.error(f"Prompt模块不完整，缺失: {missing_modules}")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.FORMAT_ERROR.value,
                    exception_detail=f"Prompt模块不完整，缺失: {', '.join(missing_modules)}",
                    retry_count=0,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.llm.model_name,
            )

        # 2. 输入数据合规性校验
        if not input_data.input_data.input_content or not input_data.input_data.input_content.strip():
            logger.error(f"输入数据为空: {input_data.input_data.input_id}")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.FORMAT_ERROR.value,
                    exception_detail="输入数据内容为空",
                    retry_count=0,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.llm.model_name,
            )

        # 3. 构建Prompt并调用LLM
        user_prompt = build_generator_user_prompt(input_data)
        gen_config = input_data.generation_config

        try:
            raw_content = self.llm.call(
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=gen_config.temperature,
                max_tokens=gen_config.max_tokens,
                max_retry=gen_config.max_retry,
                timeout=gen_config.timeout,
            )
        except LLMError as e:
            elapsed = time.time() - start_time
            logger.error(f"LLM调用失败: {e}")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.API_ERROR.value,
                    exception_detail=str(e),
                    retry_count=gen_config.max_retry,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.llm.model_name,
            )

        # 4. 生成后标准化预处理
        processed_content = preprocess_generation_output(raw_content, input_data.prompt_content.format)

        # 5. 校验生成内容完整性
        if not processed_content or not processed_content.strip():
            elapsed = time.time() - start_time
            logger.warning(f"生成后内容为空（原始内容长度: {len(raw_content)}）")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.EMPTY_CONTENT.value,
                    exception_detail="生成内容经预处理后为空",
                    retry_count=gen_config.max_retry,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.llm.model_name,
            )

        elapsed = time.time() - start_time
        logger.info(f"生成成功: input_id={input_data.input_data.input_id}, "
                     f"耗时={elapsed:.1f}s, 内容长度={len(processed_content)}")

        return GeneratorOutput(
            task_id=input_data.task_id,
            input_id=input_data.input_data.input_id,
            prompt_version=input_data.prompt_version,
            generation_status=GenerationStatus.SUCCESS,
            generation_content=processed_content,
            generation_time=datetime.now().isoformat(),
            model_info=self.llm.model_name,
        )

    async def async_generate(self, input_data: GeneratorInput) -> GeneratorOutput:
        """异步执行单次生成任务（与 generate 逻辑完全一致）"""
        if not self.async_llm:
            return self.generate(input_data)

        start_time = time.time()

        missing_modules = input_data.prompt_content.validate_completeness()
        if missing_modules:
            logger.error(f"Prompt模块不完整，缺失: {missing_modules}")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.FORMAT_ERROR.value,
                    exception_detail=f"Prompt模块不完整，缺失: {', '.join(missing_modules)}",
                    retry_count=0,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.async_llm.model_name,
            )

        if not input_data.input_data.input_content or not input_data.input_data.input_content.strip():
            logger.error(f"输入数据为空: {input_data.input_data.input_id}")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.FORMAT_ERROR.value,
                    exception_detail="输入数据内容为空",
                    retry_count=0,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.async_llm.model_name,
            )

        user_prompt = build_generator_user_prompt(input_data)
        gen_config = input_data.generation_config

        try:
            raw_content = await self.async_llm.call(
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=gen_config.temperature,
                max_tokens=gen_config.max_tokens,
                max_retry=gen_config.max_retry,
                timeout=gen_config.timeout,
            )
        except LLMError as e:
            logger.error(f"[Async] LLM调用失败: {e}")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.API_ERROR.value,
                    exception_detail=str(e),
                    retry_count=gen_config.max_retry,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.async_llm.model_name,
            )

        processed_content = preprocess_generation_output(raw_content, input_data.prompt_content.format)

        if not processed_content or not processed_content.strip():
            logger.warning(f"[Async] 生成后内容为空（原始内容长度: {len(raw_content)}）")
            return GeneratorOutput(
                task_id=input_data.task_id,
                input_id=input_data.input_data.input_id,
                prompt_version=input_data.prompt_version,
                generation_status=GenerationStatus.EXCEPTION,
                exception_info=ExceptionInfo(
                    exception_type=ExceptionType.EMPTY_CONTENT.value,
                    exception_detail="生成内容经预处理后为空",
                    retry_count=gen_config.max_retry,
                ),
                generation_time=datetime.now().isoformat(),
                model_info=self.async_llm.model_name,
            )

        elapsed = time.time() - start_time
        logger.info(f"[Async] 生成成功: input_id={input_data.input_data.input_id}, "
                     f"耗时={elapsed:.1f}s, 内容长度={len(processed_content)}")

        return GeneratorOutput(
            task_id=input_data.task_id,
            input_id=input_data.input_data.input_id,
            prompt_version=input_data.prompt_version,
            generation_status=GenerationStatus.SUCCESS,
            generation_content=processed_content,
            generation_time=datetime.now().isoformat(),
            model_info=self.async_llm.model_name,
        )

    def batch_generate(self, inputs: list[GeneratorInput]) -> list[GeneratorOutput]:
        """批量生成"""
        results = []
        for inp in inputs:
            results.append(self.generate(inp))
        return results

    async def async_batch_generate(self, inputs: list[GeneratorInput]) -> list[GeneratorOutput]:
        """异步批量生成（所有输入并行处理）"""
        tasks = [self.async_generate(inp) for inp in inputs]
        return list(await asyncio.gather(*tasks))

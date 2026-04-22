from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Optional

from openai import AsyncOpenAI, OpenAI

from src.config.settings import settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """LLM调用异常基类"""
    pass


class LLMTimeoutError(LLMError):
    """超时异常"""
    pass


class LLMRateLimitError(LLMError):
    """限流异常"""
    pass


class LLMClient:
    """LLM API客户端，支持指数退避重试"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 4096,
    ):
        self.client = OpenAI(
            api_key=api_key or settings.llm.api_key,
            base_url=base_url or settings.llm.base_url,
        )
        self.model_name = model_name or settings.llm.model_name
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retry: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> str:
        """
        调用LLM，支持指数退避重试。

        Returns:
            LLM生成的文本内容

        Raises:
            LLMError: 重试耗尽后仍失败
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or self.default_max_tokens
        max_retry = max_retry if max_retry is not None else settings.generation.max_retry
        timeout = timeout or settings.generation.timeout

        last_exception: Optional[Exception] = None
        retry_delays = [2, 4, 8]  # 指数退避：2s, 4s, 8s

        for attempt in range(max_retry):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                content = response.choices[0].message.content
                if not content or not content.strip():
                    raise LLMError("LLM返回内容为空")
                return content.strip()

            except Exception as e:
                last_exception = e
                error_msg = str(e)

                if "timeout" in error_msg.lower():
                    logger.warning(f"LLM调用超时，第{attempt + 1}次重试...")
                elif "rate_limit" in error_msg.lower():
                    logger.warning(f"LLM触发限流，第{attempt + 1}次重试...")
                else:
                    logger.warning(f"LLM调用异常: {error_msg}，第{attempt + 1}次重试...")

                if attempt < max_retry - 1:
                    delay = retry_delays[attempt] if attempt < len(retry_delays) else 8
                    time.sleep(delay)

        raise LLMError(f"LLM调用失败，已重试{max_retry}次。最后错误: {last_exception}")

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_retry: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> dict:
        """
        调用LLM并解析JSON输出，内置自动修复机制。

        Returns:
            解析后的字典

        Raises:
            LLMError: 重试耗尽后仍失败
        """
        # 尝试正常调用和JSON解析
        raw_content = self.call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retry=max_retry,
            timeout=timeout,
        )

        # 尝试提取JSON
        parsed = extract_json(raw_content)
        if parsed is not None:
            return parsed

        # JSON格式有误，尝试自动修复（最多2次）
        repair_max = 2
        for repair_attempt in range(repair_max):
            logger.info(f"JSON格式修复，第{repair_attempt + 1}次尝试...")
            repair_prompt = (
                f"以下是一段本应输出纯JSON的内容，但格式有误。请修复为合法的JSON格式，"
                f"仅输出JSON，不得添加任何解释性文本。\n\n"
                f"原始内容：\n{raw_content}"
            )
            try:
                repaired_content = self.call(
                    system_prompt="你是JSON格式修复专家，仅输出修复后的合法JSON。",
                    user_prompt=repair_prompt,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    max_retry=1,
                )
                parsed = extract_json(repaired_content)
                if parsed is not None:
                    return parsed
            except LLMError:
                continue

        raise LLMError(f"JSON格式修复失败。原始内容前200字符: {raw_content[:200]}")


def extract_json(text: str) -> Optional[dict]:
    """
    从文本中提取JSON对象。
    支持：纯JSON、markdown代码块包裹的JSON、混合文本中的JSON。
    """
    if not text:
        return None

    # 1. 尝试直接解析
    try:
        result = json.loads(text.strip())
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # 2. 尝试从markdown代码块提取
    code_block_pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    matches = re.findall(code_block_pattern, text, re.DOTALL)
    for match in matches:
        try:
            result = json.loads(match.strip())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            continue

    # 3. 尝试提取最外层的JSON对象
    brace_pattern = r"\{.*\}"
    brace_matches = re.findall(brace_pattern, text, re.DOTALL)
    for match in brace_matches:
        try:
            result = json.loads(match)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            continue

    return None


class AsyncLLMClient:
    """异步LLM API客户端，基于AsyncOpenAI，支持指数退避重试和并发控制。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 4096,
        max_concurrency: int = 10,
    ):
        self.client = AsyncOpenAI(
            api_key=api_key or settings.llm.api_key,
            base_url=base_url or settings.llm.base_url,
        )
        self.model_name = model_name or settings.llm.model_name
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retry: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> str:
        """异步调用LLM，支持信号量并发控制和指数退避重试。"""
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or self.default_max_tokens
        max_retry = max_retry if max_retry is not None else settings.generation.max_retry
        timeout = timeout or settings.generation.timeout

        last_exception: Optional[Exception] = None
        retry_delays = [2, 4, 8]

        async with self._semaphore:
            for attempt in range(max_retry):
                try:
                    response = await self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=timeout,
                    )
                    content = response.choices[0].message.content
                    if not content or not content.strip():
                        raise LLMError("LLM返回内容为空")
                    return content.strip()

                except Exception as e:
                    last_exception = e
                    error_msg = str(e)

                    if "timeout" in error_msg.lower():
                        logger.warning(f"[Async] LLM调用超时，第{attempt + 1}次重试...")
                    elif "rate_limit" in error_msg.lower():
                        logger.warning(f"[Async] LLM触发限流，第{attempt + 1}次重试...")
                    else:
                        logger.warning(f"[Async] LLM调用异常: {error_msg}，第{attempt + 1}次重试...")

                    if attempt < max_retry - 1:
                        delay = retry_delays[attempt] if attempt < len(retry_delays) else 8
                        await asyncio.sleep(delay)

        raise LLMError(f"LLM调用失败，已重试{max_retry}次。最后错误: {last_exception}")

    async def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_retry: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> dict:
        """异步调用LLM并解析JSON输出。"""
        raw_content = await self.call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retry=max_retry,
            timeout=timeout,
        )

        parsed = extract_json(raw_content)
        if parsed is not None:
            return parsed

        repair_max = 2
        for repair_attempt in range(repair_max):
            logger.info(f"[Async] JSON格式修复，第{repair_attempt + 1}次尝试...")
            repair_prompt = (
                f"以下是一段本应输出纯JSON的内容，但格式有误。请修复为合法的JSON格式，"
                f"仅输出JSON，不得添加任何解释性文本。\n\n"
                f"原始内容：\n{raw_content}"
            )
            try:
                repaired_content = await self.call(
                    system_prompt="你是JSON格式修复专家，仅输出修复后的合法JSON。",
                    user_prompt=repair_prompt,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    max_retry=1,
                )
                parsed = extract_json(repaired_content)
                if parsed is not None:
                    return parsed
            except LLMError:
                continue

        raise LLMError(f"JSON格式修复失败。原始内容前200字符: {raw_content[:200]}")


def preprocess_generation_output(content: str, output_format: str = "") -> str:
    """
    生成后标准化预处理：
    - 去除首尾空白
    - 按格式要求提取核心内容（如JSON输出则提取纯JSON块）
    """
    content = content.strip()

    # 如果需要JSON输出，尝试提取纯JSON块
    if "json" in output_format.lower() or output_format.strip() == "":
        json_block = extract_json(content)
        if json_block is not None:
            return json.dumps(json_block, ensure_ascii=False, indent=2)

    # 去除冗余markdown包裹
    content = re.sub(r"^```\w*\n?", "", content)
    content = re.sub(r"\n?```$", "", content)
    content = content.strip()

    return content

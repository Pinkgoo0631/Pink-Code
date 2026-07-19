from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Literal

import httpx

from .config.schema import ProviderConfig, ThinkingConfig
from .conversation import ConversationManager, Message


@dataclass
class StreamChunk:
    """所有供应商统一输出的流事件。"""

    type: Literal[
        "thinking_start",
        "thinking_delta",
        "thinking_complete",
        "text_delta",
        "done",
        "error",
    ]
    content: str = ""
    signature: str | None = None
    stop_reason: str | None = None
    error_message: str = ""


class LLMError(Exception):
    pass


class LLMClient(ABC):
    """与供应商无关的流式客户端接口。"""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def stream(
        self, conversation: ConversationManager
    ) -> AsyncIterator[StreamChunk]:
        if False:
            yield StreamChunk(type="done")


class AnthropicClient(LLMClient):
    _ANTHROPIC_VERSION = "2023-06-01"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._thinking_config: ThinkingConfig | None = config.get_thinking_config()
        self._thinking_text = ""
        self._thinking_signature = ""
        self._in_thinking = False

    def _serialize_messages(self, messages: list[Message]) -> list[dict]:
        serialized: list[dict] = []
        for message in messages:
            # Anthropic 的 system prompt 走独立字段；当前对话层不注入 system 消息。
            if message.role == "system":
                continue
            blocks: list[dict] = []
            for block in message.content:
                if block.type == "text":
                    blocks.append({"type": "text", "text": block.text})
                elif block.type == "thinking":
                    item: dict = {"type": "thinking", "thinking": block.text}
                    if block.signature:
                        item["signature"] = block.signature
                    blocks.append(item)
            serialized.append({"role": message.role, "content": blocks})
        return serialized

    def _build_body(self, conversation: ConversationManager) -> dict:
        body: dict = {
            "model": self.config.model,
            "max_tokens": self.config.get_max_output_tokens(),
            "stream": True,
            "messages": self._serialize_messages(conversation.get_messages()),
        }
        if self._thinking_config and self._thinking_config.enabled:
            body["thinking"] = {
                "type": "enabled",
                "budget_tokens": self._thinking_config.budget_tokens,
            }
        return body

    async def stream(
        self, conversation: ConversationManager
    ) -> AsyncIterator[StreamChunk]:
        self._thinking_text = ""
        self._thinking_signature = ""
        self._in_thinking = False

        url = self.config.base_url.rstrip("/") + "/v1/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": self._ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(600.0, connect=10.0)
            ) as http:
                async with http.stream(
                    "POST", url, headers=headers, json=self._build_body(conversation)
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        yield StreamChunk(
                            type="error",
                            error_message=(
                                f"API error {response.status_code}: "
                                f"{body.decode(errors='replace')}"
                            ),
                        )
                        return

                    event_name = ""
                    data_lines: list[str] = []
                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line and data_lines:
                            payload = self._decode_event(data_lines)
                            if isinstance(payload, StreamChunk):
                                yield payload
                                return
                            async for chunk in self._handle_event(event_name, payload):
                                yield chunk
                            event_name = ""
                            data_lines = []
                            continue
                        if not line or line.startswith(":"):
                            continue
                        field, _, value = line.partition(":")
                        if field == "event":
                            event_name = value.lstrip()
                        elif field == "data":
                            data_lines.append(value.lstrip())

                    # 兼容最后一个事件后没有空行的服务。
                    if data_lines:
                        payload = self._decode_event(data_lines)
                        if isinstance(payload, StreamChunk):
                            yield payload
                            return
                        async for chunk in self._handle_event(event_name, payload):
                            yield chunk
        except httpx.HTTPError as exc:
            yield StreamChunk(type="error", error_message=f"Network error: {exc}")

    @staticmethod
    def _decode_event(data_lines: list[str]) -> dict | StreamChunk:
        try:
            return json.loads("\n".join(data_lines))
        except json.JSONDecodeError as exc:
            return StreamChunk(
                type="error", error_message=f"Invalid stream event: {exc}"
            )

    async def _handle_event(
        self, event_name: str, data: dict
    ) -> AsyncIterator[StreamChunk]:
        del event_name  # 兼容实现通常只保证 payload.type 正确。
        event_type = data.get("type", "")

        if event_type == "content_block_start":
            block = data.get("content_block", {})
            if block.get("type") == "thinking":
                self._in_thinking = True
                yield StreamChunk(type="thinking_start")
        elif event_type == "content_block_delta":
            delta = data.get("delta", {})
            delta_type = delta.get("type", "")
            if delta_type == "thinking_delta":
                text = delta.get("thinking", "")
                self._thinking_text += text
                yield StreamChunk(type="thinking_delta", content=text)
            elif delta_type == "signature_delta":
                self._thinking_signature += delta.get("signature", "")
            elif delta_type == "text_delta":
                yield StreamChunk(type="text_delta", content=delta.get("text", ""))
        elif event_type == "content_block_stop" and self._in_thinking:
            self._in_thinking = False
            yield StreamChunk(
                type="thinking_complete",
                content=self._thinking_text,
                signature=self._thinking_signature or None,
            )
        elif event_type == "message_delta":
            yield StreamChunk(
                type="done",
                stop_reason=data.get("delta", {}).get("stop_reason"),
            )


class OpenAIClient(LLMClient):
    """使用 Chat Completions API 的 OpenAI 及兼容服务客户端。"""

    def _serialize_messages(self, messages: list[Message]) -> list[dict]:
        serialized: list[dict] = []
        for message in messages:
            # 切换供应商时不把 Anthropic thinking 当作用户可见文本发送。
            text = "\n".join(
                block.text
                for block in message.content
                if block.type == "text" and block.text
            )
            serialized.append({"role": message.role, "content": text})
        return serialized

    def _build_body(self, conversation: ConversationManager) -> dict:
        return {
            "model": self.config.model,
            "stream": True,
            "max_tokens": self.config.get_max_output_tokens(),
            "messages": self._serialize_messages(conversation.get_messages()),
        }

    async def stream(
        self, conversation: ConversationManager
    ) -> AsyncIterator[StreamChunk]:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "content-type": "application/json",
        }
        thinking_text = ""
        done_emitted = False

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(300.0, connect=10.0)
            ) as http:
                async with http.stream(
                    "POST", url, headers=headers, json=self._build_body(conversation)
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        yield StreamChunk(
                            type="error",
                            error_message=(
                                f"API error {response.status_code}: "
                                f"{body.decode(errors='replace')}"
                            ),
                        )
                        return

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            if not done_emitted:
                                yield StreamChunk(type="done", stop_reason="stop")
                            return
                        try:
                            data = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        choices = data.get("choices", [])
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta", {})

                        text = delta.get("content", "")
                        if text:
                            yield StreamChunk(type="text_delta", content=text)

                        reasoning = delta.get("reasoning_content", "")
                        if reasoning:
                            if not thinking_text:
                                yield StreamChunk(type="thinking_start")
                            thinking_text += reasoning
                            yield StreamChunk(type="thinking_delta", content=reasoning)

                        finish_reason = choice.get("finish_reason")
                        if finish_reason and not done_emitted:
                            if thinking_text:
                                yield StreamChunk(
                                    type="thinking_complete", content=thinking_text
                                )
                            yield StreamChunk(type="done", stop_reason=finish_reason)
                            done_emitted = True
        except httpx.HTTPError as exc:
            yield StreamChunk(type="error", error_message=f"Network error: {exc}")


def create_client(config: ProviderConfig) -> LLMClient:
    if config.protocol == "anthropic":
        return AnthropicClient(config)
    if config.protocol == "openai":
        return OpenAIClient(config)
    raise ValueError(f"Unknown protocol: {config.protocol}")

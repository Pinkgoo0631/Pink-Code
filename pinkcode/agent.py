from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator

from .client import LLMClient, StreamChunk
from .conversation import ContentBlock, ConversationManager


@dataclass
class StreamText:
    text: str


@dataclass
class ThinkingText:
    text: str


@dataclass
class ErrorEvent:
    message: str


@dataclass
class LoopComplete:
    total_turns: int


AgentEvent = StreamText | ThinkingText | ErrorEvent | LoopComplete


@dataclass
class LLMResponse:
    """一次完整流式响应的供应商无关表示。"""

    text: str = ""
    thinking_blocks: list[ContentBlock] = field(default_factory=list)
    stop_reason: str = ""
    error: str = ""


class StreamCollector:
    """把 client 层的协议事件转换成 Agent/UI 事件并收集最终响应。"""

    def __init__(self) -> None:
        self.response = LLMResponse()
        self._thinking_text = ""

    async def consume(
        self, stream: AsyncIterator[StreamChunk]
    ) -> AsyncIterator[AgentEvent]:
        async for chunk in stream:
            if chunk.type == "text_delta":
                self.response.text += chunk.content
                yield StreamText(text=chunk.content)
            elif chunk.type == "thinking_start":
                self._thinking_text = ""
            elif chunk.type == "thinking_delta":
                self._thinking_text += chunk.content
                yield ThinkingText(text=chunk.content)
            elif chunk.type == "thinking_complete":
                thinking = chunk.content or self._thinking_text
                if thinking:
                    self.response.thinking_blocks.append(
                        ContentBlock(
                            type="thinking",
                            text=thinking,
                            signature=chunk.signature,
                        )
                    )
                self._thinking_text = ""
            elif chunk.type == "done":
                self.response.stop_reason = chunk.stop_reason or "end_turn"
            elif chunk.type == "error":
                self.response.error = chunk.error_message
                yield ErrorEvent(message=chunk.error_message)

        # 部分兼容服务没有 thinking_complete，保留已经收到的 thinking delta。
        if self._thinking_text and not self.response.error:
            self.response.thinking_blocks.append(
                ContentBlock(type="thinking", text=self._thinking_text)
            )
            self._thinking_text = ""


class Agent:
    """负责一次 LLM 回合的流式编排和会话状态提交。"""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    async def run(
        self, conversation: ConversationManager
    ) -> AsyncIterator[AgentEvent]:
        collector = StreamCollector()
        try:
            async for event in collector.consume(self.client.stream(conversation)):
                yield event
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield ErrorEvent(message=f"Unexpected agent error: {exc}")
            return

        response = collector.response
        if response.error:
            return

        blocks = list(response.thinking_blocks)
        if response.text:
            blocks.append(ContentBlock(type="text", text=response.text))
        conversation.add_assistant_message(blocks)
        yield LoopComplete(total_turns=1)

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ContentBlock:
    """供应商无关的消息内容块。"""

    type: Literal["text", "thinking"]
    text: str = ""
    signature: str | None = None


@dataclass
class Message:
    role: Literal["user", "assistant", "system"]
    content: list[ContentBlock] = field(default_factory=list)


@dataclass
class ConversationManager:
    """维护跨轮次、跨供应商可复用的对话历史。"""

    history: list[Message] = field(default_factory=list)
    max_tokens: int = 64_000

    @property
    def messages(self) -> list[Message]:
        """兼容旧版 ConversationHistory.messages。"""
        return self.history

    def add_user_message(self, text: str) -> None:
        self.history.append(
            Message(role="user", content=[ContentBlock(type="text", text=text)])
        )
        self._trim()

    def add_assistant_message(self, blocks: list[ContentBlock]) -> None:
        if blocks:
            self.history.append(Message(role="assistant", content=list(blocks)))
            self._trim()

    # 兼容旧版简写接口。
    def add_user(self, text: str) -> None:
        self.add_user_message(text)

    def add_assistant(self, blocks: list[ContentBlock]) -> None:
        self.add_assistant_message(blocks)

    def get_messages(self) -> list[Message]:
        """返回消息快照，客户端不能直接改写会话状态。"""
        return list(self.history)

    def replace_history(self, messages: list[Message]) -> None:
        self.history = list(messages)
        self._trim()

    def clear(self) -> None:
        self.history.clear()

    @staticmethod
    def _estimate_tokens(message: Message) -> int:
        chars = sum(len(block.text) for block in message.content)
        return max(1, chars // 4)

    def _trim(self) -> None:
        """按完整轮次裁剪，确保不会留下孤立的旧 assistant 消息。"""
        total = sum(self._estimate_tokens(message) for message in self.history)
        while total > self.max_tokens and len(self.history) > 2:
            removed = self.history.pop(0)
            total -= self._estimate_tokens(removed)
            if removed.role == "user" and self.history:
                paired = self.history.pop(0)
                total -= self._estimate_tokens(paired)


# 旧名称保留为别名，第三方代码无需立即迁移。
ConversationHistory = ConversationManager

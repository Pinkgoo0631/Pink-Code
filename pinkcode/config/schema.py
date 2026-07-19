from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Protocol = Literal["anthropic", "openai"]


@dataclass
class ThinkingConfig:
    enabled: bool = False
    budget_tokens: int = 2048


@dataclass
class ProviderConfig:
    name: str
    protocol: Protocol
    model: str
    base_url: str
    api_key: str = ""
    thinking: bool | dict = False
    max_output_tokens: int = 4096

    def __post_init__(self) -> None:
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        thinking = self.get_thinking_config()
        if thinking and thinking.budget_tokens <= 0:
            raise ValueError("thinking.budget_tokens must be positive")

    def get_thinking_config(self) -> ThinkingConfig | None:
        if isinstance(self.thinking, bool):
            return ThinkingConfig(enabled=self.thinking) if self.thinking else None
        if isinstance(self.thinking, dict):
            return ThinkingConfig(**self.thinking)
        return None

    def get_max_output_tokens(self) -> int:
        thinking = self.get_thinking_config()
        if thinking and thinking.enabled:
            return max(self.max_output_tokens, thinking.budget_tokens + 1024)
        return self.max_output_tokens

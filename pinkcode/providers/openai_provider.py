"""旧名称兼容层；OpenAI 实现位于 pinkcode.client。"""

from ..client import OpenAIClient

OpenAIProvider = OpenAIClient

__all__ = ["OpenAIProvider"]

"""旧名称兼容层；Anthropic 实现位于 pinkcode.client。"""

from ..client import AnthropicClient

AnthropicProvider = AnthropicClient

__all__ = ["AnthropicProvider"]

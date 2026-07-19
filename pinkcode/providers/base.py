"""旧名称兼容层；统一客户端接口位于 pinkcode.client。"""

from ..client import LLMClient

BaseProvider = LLMClient

__all__ = ["BaseProvider"]

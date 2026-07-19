"""旧名称兼容层；客户端工厂位于 pinkcode.client。"""

from ..client import create_client

create_provider = create_client

__all__ = ["create_provider"]

from __future__ import annotations

import sys

from .config.loader import load_config
from .conversation import ConversationManager
from .tui.app import PinkCodeApp


def main() -> None:
    configs = load_config()
    if not configs:
        print("Error: no valid configuration in ~/.pinkcode/config.yaml")
        print("Create one — see config.example.yaml")
        sys.exit(1)

    if any(config.thinking and config.protocol == "openai" for config in configs):
        print(
            "Note: extended thinking is not supported by OpenAI; "
            "it will be ignored."
        )

    conversation = ConversationManager()
    app = PinkCodeApp(providers=configs, conversation=conversation)
    app.run()

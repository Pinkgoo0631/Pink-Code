from __future__ import annotations

from pinkcode.client import AnthropicClient, OpenAIClient
from pinkcode.config.loader import load_config
from pinkcode.config.schema import ProviderConfig
from pinkcode.conversation import ContentBlock, ConversationManager, Message


def test_config_accepts_mewcode_provider_envelope(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        """
providers:
  - name: local
    protocol: openai
    model: local-model
    base_url: http://localhost:8000/v1
    api_key: test
""",
        encoding="utf-8",
    )

    configs = load_config(str(path))

    assert len(configs) == 1
    assert configs[0].name == "local"
    assert configs[0].model == "local-model"


def test_cross_provider_serialization_keeps_only_compatible_blocks():
    messages = [
        Message(
            role="assistant",
            content=[
                ContentBlock(type="thinking", text="secret", signature="sig"),
                ContentBlock(type="text", text="visible"),
            ],
        )
    ]
    openai = OpenAIClient(
        ProviderConfig(
            name="openai",
            protocol="openai",
            model="gpt-test",
            base_url="http://localhost/v1",
            api_key="test",
        )
    )
    anthropic = AnthropicClient(
        ProviderConfig(
            name="anthropic",
            protocol="anthropic",
            model="claude-test",
            base_url="http://localhost",
            api_key="test",
        )
    )

    assert openai._serialize_messages(messages) == [
        {"role": "assistant", "content": "visible"}
    ]
    assert anthropic._serialize_messages(messages) == [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "secret", "signature": "sig"},
                {"type": "text", "text": "visible"},
            ],
        }
    ]


def test_history_trims_complete_old_turns():
    history = ConversationManager(max_tokens=4)
    history.add_user("12345678")
    history.add_assistant([ContentBlock(type="text", text="abcdefgh")])
    history.add_user("latest")

    assert [message.role for message in history.messages] == ["user"]
    assert history.messages[0].content[0].text == "latest"

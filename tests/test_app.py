from __future__ import annotations

import asyncio
import sys
from functools import wraps
from unittest.mock import patch

from pinkcode.client import LLMClient, StreamChunk
from pinkcode.config.schema import ProviderConfig
from pinkcode.conversation import ContentBlock, ConversationManager
from pinkcode.tui.app import PinkCodeApp
from pinkcode.tui.app import ChatInput


# ── Mock Provider ──────────────────────────────────────────

class MockClient(LLMClient):
    def __init__(self, scenario: str = "text") -> None:
        cfg = ProviderConfig(
            name="mock", protocol="anthropic", model="mock",
            base_url="http://localhost", api_key="mock", thinking=False,
        )
        super().__init__(cfg)
        self._scenario = scenario
        self._text = ""
        self._thinking_text = ""
        self._signature = ""

    async def stream(self, conversation: ConversationManager):
        if self._scenario == "thinking":
            yield StreamChunk(type="thinking_start")
            for token in ["I ", "need ", "to ", "think "]:
                self._thinking_text += token
                yield StreamChunk(type="thinking_delta", content=token)
                await asyncio.sleep(0)
            self._signature = "sig_mock"
            for token in ["Hello", " ", "World"]:
                self._text += token
                yield StreamChunk(type="text_delta", content=token)
                await asyncio.sleep(0)
            yield StreamChunk(type="done", stop_reason="end_turn")

        elif self._scenario == "error":
            yield StreamChunk(
                type="error",
                error_message="Connection refused",
            )

        else:
            for token in ["Hi ", "there", "!"]:
                self._text += token
                yield StreamChunk(type="text_delta", content=token)
                await asyncio.sleep(0)
            yield StreamChunk(type="done", stop_reason="end_turn")
            if self._scenario == "double_done":
                yield StreamChunk(type="done", stop_reason="end_turn")

# ── Helpers ────────────────────────────────────────────────

def _make_app(scenario: str = "text") -> PinkCodeApp:
    client = MockClient(scenario=scenario)
    conversation = ConversationManager()
    return PinkCodeApp(provider=client, conversation=conversation)


def _focus_input(app: PinkCodeApp) -> None:
    app.query_one("#message-input").focus()


def async_test(func):
    """让 Textual 异步测试同时兼容 pytest 和直接脚本执行。"""
    @wraps(func)
    def wrapper():
        return asyncio.run(func())

    return wrapper


def test_banner_shows_full_working_directory():
    app = _make_app("text")
    with patch("pinkcode.tui.app.os.getcwd", return_value=r"C:\workspace\demo"):
        banner = app._make_banner()

    assert r"C:\workspace\demo" in banner.plain


# ── Tests ──────────────────────────────────────────────────

@async_test
async def test_plain_text_response():
    app = _make_app("text")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        _focus_input(app)
        await pilot.press(*"hello", "enter")
        await asyncio.sleep(0.2)

        chat = app.query_one("#chat-container")
        user_msgs = list(chat.query(".user-msg"))
        response_msgs = list(chat.query(".response-msg"))

        assert len(user_msgs) == 1, f"Expected 1 user msg, got {len(user_msgs)}"
        assert len(response_msgs) == 1, f"Expected 1 response, got {len(response_msgs)}"

    print("  test_plain_text_response PASS")


@async_test
async def test_thinking_response():
    app = _make_app("thinking")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        _focus_input(app)
        await pilot.press(*"prove", "enter")
        await asyncio.sleep(0.3)

        chat = app.query_one("#chat-container")
        thinking_msgs = list(chat.query(".thinking-msg"))
        response_msgs = list(chat.query(".response-msg"))
        seps = list(chat.query(".separator"))

        assert len(thinking_msgs) == 1, f"Expected 1 thinking, got {len(thinking_msgs)}"
        assert len(response_msgs) == 1, f"Expected 1 response, got {len(response_msgs)}"
        assert len(seps) == 1, "Expected separator between thinking and text"

    print("  test_thinking_response PASS")


@async_test
async def test_error_handling():
    app = _make_app("error")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        _focus_input(app)
        await pilot.press(*"test", "enter")
        await asyncio.sleep(0.2)

        chat = app.query_one("#chat-container")
        error_msgs = list(chat.query(".error-msg"))
        assert len(error_msgs) == 1, f"Expected 1 error, got {len(error_msgs)}"

    print("  test_error_handling PASS")


@async_test
async def test_multi_turn():
    app = _make_app("text")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        _focus_input(app)
        await pilot.press(*"msg1", "enter")
        await asyncio.sleep(0.2)

        _focus_input(app)
        await pilot.press(*"msg2", "enter")
        await asyncio.sleep(0.2)

        chat = app.query_one("#chat-container")
        user_msgs = list(chat.query(".user-msg"))
        response_msgs = list(chat.query(".response-msg"))

        assert len(user_msgs) == 2, f"Expected 2 user msgs, got {len(user_msgs)}"
        assert len(response_msgs) == 2, f"Expected 2 responses, got {len(response_msgs)}"

    print("  test_multi_turn PASS")


@async_test
async def test_history_committed_once_per_turn():
    app = _make_app("double_done")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        _focus_input(app)
        await pilot.press(*"hello", "enter")
        await asyncio.sleep(0.2)

        assert [message.role for message in app.conversation.history] == [
            "user",
            "assistant",
        ]
        text = app.conversation.history[-1].content[-1].text
        assert text == "Hi there!"

    print("  test_history_committed_once_per_turn PASS")


@async_test
async def test_default_provider_and_switching():
    providers = [
        ProviderConfig(
            name="claude",
            protocol="anthropic",
            model="claude-test",
            base_url="http://localhost",
            api_key="mock",
        ),
        ProviderConfig(
            name="openai",
            protocol="openai",
            model="gpt-test",
            base_url="http://localhost/v1",
            api_key="mock",
        ),
    ]
    app = PinkCodeApp(providers=providers, conversation=ConversationManager())
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        assert app.client is not None
        assert app.client.config.name == "claude"
        assert str(app.query_one("#model-label").render()) == "claude-test"
        assert not app.query_one("#provider-select").display

        await pilot.press("ctrl+p", "down", "enter")
        await asyncio.sleep(0.1)
        assert app.client.config.name == "openai"
        assert str(app.query_one("#model-label").render()) == "gpt-test"

    print("  test_default_provider_and_switching PASS")


@async_test
async def test_input_reenables_after_stream():
    app = _make_app("text")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        _focus_input(app)
        await pilot.press(*"hello", "enter")
        await asyncio.sleep(0.2)

        inp = app.query_one("#message-input")
        assert not inp.disabled, "Input should be re-enabled after streaming"

    print("  test_input_reenables_after_stream PASS")


@async_test
async def test_welcome_dismissed():
    """After the first message, the welcome banner should be gone."""
    app = _make_app("text")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        # Welcome should be present before first message
        chat = app.query_one("#chat-container")
        welcome = list(chat.query(".welcome"))
        assert len(welcome) == 1, "Expected welcome banner on startup"

        _focus_input(app)
        await pilot.press(*"hello", "enter")
        await asyncio.sleep(0.2)

        # Welcome should be gone
        welcome = list(chat.query(".welcome"))
        assert len(welcome) == 0, f"Expected welcome gone, got {len(welcome)}"

    print("  test_welcome_dismissed PASS")


@async_test
async def test_claude_style_layout():
    """The shell keeps the same visual hierarchy as Claude Code."""
    app = _make_app("text")
    async with app.run_test(size=(100, 30)):
        await asyncio.sleep(0.2)

        assert app.query_one("#title-bar")
        assert app.query_one("#chat-container")
        assert app.query_one("#input-container")
        assert str(app.query_one("#prompt-glyph").render()) == "❯"
        assert app.query_one("#status-bar")
        assert isinstance(app.query_one("#message-input"), ChatInput)
        assert str(app.query_one("#model-label").render()) == "mock"

    print("  test_claude_style_layout PASS")


@async_test
async def test_multiline_input_and_history():
    app = _make_app("text")
    async with app.run_test() as pilot:
        await asyncio.sleep(0.2)
        inp = app.query_one("#message-input", ChatInput)
        inp.focus()

        await pilot.press(*"first", "shift+enter", *"second")
        assert inp.text == "first\nsecond"

        await pilot.press("enter")
        await asyncio.sleep(0.2)
        inp.focus()
        await pilot.press("up")
        assert inp.text == "first\nsecond"

    print("  test_multiline_input_and_history PASS")


# ── Runner ─────────────────────────────────────────────────

def main():
    print("PinkCode TUI tests\n")
    tests = [
        test_plain_text_response,
        test_thinking_response,
        test_error_handling,
        test_multi_turn,
        test_history_committed_once_per_turn,
        test_default_provider_and_switching,
        test_input_reenables_after_stream,
        test_welcome_dismissed,
        test_claude_style_layout,
        test_multiline_input_and_history,
    ]
    passed = failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed out of {len(tests)}")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message as TextualMessage
from textual.theme import Theme
from textual.widgets import Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ..agent import Agent, ErrorEvent, LoopComplete, StreamText, ThinkingText
from ..client import LLMClient, create_client
from ..config.schema import ProviderConfig
from ..conversation import ConversationManager

from .ascii_logo import LOGO_LINES
from .driver import PinkCodeDriver
from .theme import ACCENT, BACKGROUND, ERROR, MUTED, TEXT

SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class ChatInput(TextArea):
    """Claude Code 风格的多行输入框。"""

    BINDINGS = [
        Binding("enter", "submit", "Send", priority=True),
        Binding("shift+enter", "newline", "New line", priority=True),
        Binding("ctrl+j", "newline", "New line", priority=True),
        Binding("up", "history_up", "Previous prompt", priority=True),
        Binding("down", "history_down", "Next prompt", priority=True),
    ]

    class Submitted(TextualMessage):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cursor_blink = False
        self._history: list[str] = []
        self._history_index = -1
        self._draft = ""

    def action_submit(self) -> None:
        text = self.text.strip()
        if not text:
            return
        self._history.append(text)
        self._history_index = -1
        self._draft = ""
        self.clear()
        self.post_message(self.Submitted(text))

    def action_newline(self) -> None:
        self.insert("\n")

    def action_history_up(self) -> None:
        if not self._history:
            return
        if self._history_index < 0:
            self._draft = self.text
            self._history_index = len(self._history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        else:
            return
        self.clear()
        self.insert(self._history[self._history_index])

    def action_history_down(self) -> None:
        if self._history_index < 0:
            return
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            value = self._history[self._history_index]
        else:
            self._history_index = -1
            value = self._draft
        self.clear()
        self.insert(value)


_PINKCODE_THEME = Theme(
    name="pinkcode",
    primary=ACCENT,
    background=BACKGROUND,
    surface=BACKGROUND,
    panel=BACKGROUND,
    error=ERROR,
    dark=True,
)


class PinkCodeApp(App[None]):
    """PinkCode 的 Claude Code 风格终端界面。"""

    TITLE = "PinkCode"
    SUB_TITLE = "v0.2.0"
    CSS_PATH = "styles.tcss"
    INLINE_PADDING = 0
    theme = "pinkcode"
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("ctrl+p", "choose_provider", "Providers", priority=True),
        Binding("ctrl+c", "quit", "Quit", priority=True),
    ]

    def __init__(
        self,
        provider: LLMClient | None = None,
        conversation: ConversationManager | None = None,
        providers: list[ProviderConfig] | None = None,
        *,
        history: ConversationManager | None = None,
    ) -> None:
        self.client = provider
        self.agent: Agent | None = None
        self.providers = list(providers or ([provider.config] if provider else []))
        # history 是旧版关键字，仅用于平滑迁移。
        self.conversation = conversation or history or ConversationManager()
        self._stream_task: asyncio.Task[None] | None = None
        self._spinner_timer = None
        self._spinner_widget: Static | None = None
        self._spinner_index = 0
        self._stream_started = 0.0
        super().__init__(driver_class=PinkCodeDriver)

    def _make_banner(self) -> Text:
        model = self.client.config.model if self.client else "Select a provider"
        work_dir = os.getcwd()
        banner = Text()
        banner.append(f"{LOGO_LINES[0]}    ", style=f"bold {ACCENT}")
        banner.append("PinkCode ", style="bold")
        banner.append("v0.2.0\n", style=MUTED)
        banner.append(f"{LOGO_LINES[1]}   ", style=f"bold {ACCENT}")
        banner.append(f"{model}\n", style=MUTED)
        banner.append(f"{LOGO_LINES[2]}    ", style=f"bold {ACCENT}")
        banner.append(work_dir, style=MUTED)
        return banner

    def compose(self) -> ComposeResult:
        yield Static(self._make_banner(), id="title-bar")
        if len(self.providers) > 1:
            with Vertical(id="provider-select"):
                yield Static("Select a Provider", id="select-label")
                yield OptionList(
                    *(
                        Option(f"{config.name}  [{config.model}]", id=config.name)
                        for config in self.providers
                    ),
                    id="provider-list",
                )
        yield VerticalScroll(id="chat-container")
        with Vertical(id="input-container"):
            with Horizontal(id="prompt-row"):
                yield Static("❯", id="prompt-glyph")
                yield ChatInput(id="message-input")
            with Horizontal(id="status-bar"):
                yield Static("  ? for shortcuts", id="shortcut-label")
                yield Static(
                    self.client.config.model if self.client else "",
                    id="model-label",
                )

    def on_mount(self) -> None:
        self.register_theme(_PINKCODE_THEME)
        self.theme = "pinkcode"
        chat = self.query_one("#chat-container", VerticalScroll)
        chat.mount(
            Static(
                "Tips: ask about this codebase, request an edit, or paste an error.",
                classes="welcome system-msg",
            )
        )
        if self.providers:
            # 配置顺序即默认优先级；启动时直接使用第一个供应商。
            self._select_provider(self.providers[0], existing=self.client)

    def _select_provider(
        self,
        config: ProviderConfig,
        existing: LLMClient | None = None,
    ) -> None:
        """激活一个供应商；切换时保留协议无关的会话历史。"""
        self.client = existing or create_client(config)
        self.agent = Agent(self.client)
        self.query_one("#model-label", Static).update(config.model)
        self.query_one("#title-bar", Static).update(self._make_banner())
        selector = self.query("#provider-select")
        if selector:
            selector.first().display = False
        self.query_one("#chat-container").display = True
        self.query_one("#input-container").display = True
        self.query_one("#message-input", ChatInput).focus()

    def on_option_list_option_selected(
        self, event: OptionList.OptionSelected
    ) -> None:
        if event.option_list.id == "provider-list":
            self._select_provider(self.providers[event.option_index])

    def action_choose_provider(self) -> None:
        if len(self.providers) < 2:
            return
        if self._stream_task is not None and not self._stream_task.done():
            return
        selector = self.query_one("#provider-select")
        selector.display = True
        self.query_one("#chat-container").display = False
        self.query_one("#input-container").display = False
        self.query_one("#provider-list", OptionList).focus()

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        if self.agent is None:
            return
        if self._stream_task is not None and not self._stream_task.done():
            return

        chat = self.query_one("#chat-container", VerticalScroll)
        for widget in chat.query(".welcome"):
            await widget.remove()

        user_text = Text()
        user_text.append("YOU  ❯ ", style=f"bold {ACCENT}")
        user_text.append(event.text, style=f"bold {TEXT}")
        await chat.mount(Static(user_text, classes="message user-msg"))
        self.call_after_refresh(chat.scroll_end, animate=False)

        self.conversation.add_user_message(event.text)
        inp = self.query_one("#message-input", ChatInput)
        inp.disabled = True
        self._stream_task = asyncio.create_task(self._stream_assistant(chat))

    async def _start_spinner(self, chat: VerticalScroll) -> None:
        self._stream_started = time.monotonic()
        self._spinner_index = 0
        self._spinner_widget = Static(
            f"  {SPINNER_FRAMES[0]} Thinking…", classes="spinner-msg"
        )
        await chat.mount(self._spinner_widget)
        self._spinner_timer = self.set_interval(0.08, self._tick_spinner)

    def _tick_spinner(self) -> None:
        if self._spinner_widget is None:
            return
        self._spinner_index = (self._spinner_index + 1) % len(SPINNER_FRAMES)
        self._spinner_widget.update(
            f"  {SPINNER_FRAMES[self._spinner_index]} Thinking…"
        )

    async def _stop_spinner(self) -> float:
        elapsed = time.monotonic() - self._stream_started
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
            self._spinner_timer = None
        if self._spinner_widget is not None:
            await self._spinner_widget.remove()
            self._spinner_widget = None
        return elapsed

    async def _stream_assistant(self, chat: VerticalScroll) -> None:
        if self.agent is None:
            return
        response_text = ""
        response_widget: Markdown | None = None
        has_thinking = False
        await self._start_spinner(chat)

        try:
            async for event in self.agent.run(self.conversation):
                if isinstance(event, ThinkingText):
                    has_thinking = True
                elif isinstance(event, StreamText):
                    if response_widget is None:
                        response_row = Horizontal(classes="assistant-row")
                        await chat.mount(response_row)
                        await response_row.mount(
                            Static("●", classes="assistant-glyph")
                        )
                        response_widget = Markdown(
                            "", classes="message response-msg"
                        )
                        await response_row.mount(response_widget)
                    response_text += event.text
                    response_widget.update(response_text)
                    self.call_after_refresh(chat.scroll_end, animate=False)
                    await asyncio.sleep(0)
                elif isinstance(event, ErrorEvent):
                    await chat.mount(
                        Static(
                            Text.assemble(("Error: ", f"bold {ERROR}"), event.message),
                            classes="message error-msg",
                        )
                    )
                elif isinstance(event, LoopComplete):
                    pass

            elapsed = await self._stop_spinner()
            if has_thinking:
                # 保留旧选择器供集成方兼容；视觉与 Claude Code 一致，仅显示耗时摘要。
                await chat.mount(Static("", classes="separator"))
                await chat.mount(
                    Static(
                        f"  ✻ Thought for {elapsed:.1f}s",
                        classes="message thinking-msg",
                    )
                )
        except asyncio.CancelledError:
            await self._stop_spinner()
            await chat.mount(Static("  Response interrupted", classes="system-msg"))
        except Exception as exc:
            await self._stop_spinner()
            await chat.mount(
                Static(
                    Text.assemble(("Unexpected error: ", f"bold {ERROR}"), str(exc)),
                    classes="message error-msg",
                )
            )
        finally:
            inp = self.query_one("#message-input", ChatInput)
            inp.disabled = False
            inp.focus()
            self._stream_task = None
            self.call_after_refresh(chat.scroll_end, animate=False)

    def action_cancel(self) -> None:
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()

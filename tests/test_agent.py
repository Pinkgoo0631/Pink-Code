from __future__ import annotations

import asyncio

from pinkcode.agent import Agent, ErrorEvent, LoopComplete, StreamText, ThinkingText
from pinkcode.client import LLMClient, StreamChunk
from pinkcode.config.schema import ProviderConfig
from pinkcode.conversation import ConversationManager


class ScriptedClient(LLMClient):
    def __init__(self, chunks: list[StreamChunk]) -> None:
        super().__init__(
            ProviderConfig(
                name="scripted",
                protocol="anthropic",
                model="test",
                base_url="http://localhost",
                api_key="test",
            )
        )
        self.chunks = chunks

    async def stream(self, conversation: ConversationManager):
        for chunk in self.chunks:
            yield chunk
            await asyncio.sleep(0)


async def _collect(agent: Agent, conversation: ConversationManager):
    return [event async for event in agent.run(conversation)]


def test_agent_translates_stream_and_commits_one_assistant_turn():
    client = ScriptedClient(
        [
            StreamChunk(type="thinking_start"),
            StreamChunk(type="thinking_delta", content="reason"),
            StreamChunk(
                type="thinking_complete", content="reason", signature="sig"
            ),
            StreamChunk(type="text_delta", content="Hello"),
            StreamChunk(type="text_delta", content=" world"),
            StreamChunk(type="done", stop_reason="end_turn"),
            StreamChunk(type="done", stop_reason="end_turn"),
        ]
    )
    conversation = ConversationManager()
    conversation.add_user_message("hi")

    events = asyncio.run(_collect(Agent(client), conversation))

    assert [type(event) for event in events] == [
        ThinkingText,
        StreamText,
        StreamText,
        LoopComplete,
    ]
    assert [message.role for message in conversation.history] == [
        "user",
        "assistant",
    ]
    assistant = conversation.history[-1]
    assert assistant.content[0].text == "reason"
    assert assistant.content[0].signature == "sig"
    assert assistant.content[1].text == "Hello world"


def test_agent_does_not_commit_failed_response():
    client = ScriptedClient(
        [StreamChunk(type="error", error_message="Connection refused")]
    )
    conversation = ConversationManager()
    conversation.add_user_message("hi")

    events = asyncio.run(_collect(Agent(client), conversation))

    assert len(events) == 1
    assert isinstance(events[0], ErrorEvent)
    assert events[0].message == "Connection refused"
    assert [message.role for message in conversation.history] == ["user"]

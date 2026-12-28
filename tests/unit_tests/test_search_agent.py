from unittest.mock import AsyncMock, Mock

import pytest
from desearch_py import Desearch
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langchain_desearch import DesearchTool
from langchain_desearch.agent import create_search_agent
from langchain_desearch.search_tools import (
    legacy_search_tools,
    search_tools,
    twitter_tools,
)


def test_legacy_tools_are_explicit():
    assert [tool.name for tool in legacy_search_tools] == [
        "desearch_tool",
        "ai_web_links_search_tool",
        "ai_x_links_search_tool",
    ]
    for tool in legacy_search_tools:
        assert "existing customers" in tool.description
        assert tool.name not in {t.name for t in search_tools + twitter_tools}


@pytest.mark.parametrize(
    "options, name, args, method",
    [
        ({}, "search_api_tool", {"query": "ocean tides"}, "search_api"),
        (
            {"tools": [DesearchTool()]},
            "desearch_tool",
            {"prompt": "ocean tides", "tool": ["web"]},
            "ai_search",
        ),
    ],
)
def test_agent_binds_and_runs_selected_tools(monkeypatch, options, name, args, method):
    monkeypatch.setenv("DESEARCH_API_KEY", "test-key")
    response = {"results": []} if method == "search_api" else {"text": "answer"}
    call = AsyncMock(return_value=response)
    monkeypatch.setattr(Desearch, method, call)
    message = AIMessage(
        content="", tool_calls=[{"id": "call", "name": name, "args": args}]
    )
    model = Mock()

    def reply(prompt):
        system = prompt.to_messages()[0].content
        assert ("search_api_tool" in system) == (method == "search_api")
        return message

    model.bind_tools.return_value = RunnableLambda(reply)

    agent = create_search_agent(model, **options)
    expected = options.get("tools", search_tools)
    model.bind_tools.assert_called_once_with(expected)
    assert agent.tools == expected
    assert agent.invoke({"input_message": "ocean tides"})["output"] == response
    call.assert_awaited_once()
    if method == "search_api":
        call.assert_awaited_once_with(query="ocean tides")
    else:
        assert call.await_args.kwargs["prompt"] == "ocean tides"

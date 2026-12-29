from datetime import datetime

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

from .search_tools import search_tools


def create_search_agent(llm, *, tools=None, **kwargs):
    """Create an agent with the default search tools or an explicit tool list."""
    role_prompt = (
        f"You are a helpful assistant. Current date and time: {datetime.now().isoformat()}. "
        "You can use tools to search for information if needed."
    )
    if tools is None:
        tools = search_tools
        role_prompt += " Use search_api_tool for general web searches."

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", role_prompt),
            ("human", "{input_message}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt, **kwargs)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)

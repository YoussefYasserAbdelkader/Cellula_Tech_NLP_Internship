from agent.llm_loader import load_llm
from tools.context_presence_judge import build_context_presence_tool

from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool

def run_agent(input_query: str):
    llm = load_llm()
    tool = build_context_presence_tool(llm)
    tools = [tool]

    agent_prompt = PromptTemplate.from_template(
        """You are a helpful assistant that uses tools to answer user questions.

Available tools:
{tools}

Use the following format:

Question: {input}
Thought: Think about what to do
Action: The action to take, should be one of [{tool_names}]
Action Input: The input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
{agent_scratchpad}
"""
    )

    agent = create_react_agent(llm, tools, prompt=agent_prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return agent_executor.invoke({"input": input_query})

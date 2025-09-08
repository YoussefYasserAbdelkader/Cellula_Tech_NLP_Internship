from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.tools import Tool
import os

def build_context_presence_tool(llm):
    prompt_text = open("prompts/context_judge_prompt.txt").read()
    prompt = PromptTemplate.from_template(prompt_text)
    chain = LLMChain(llm=llm, prompt=prompt)
    return Tool.from_function(
        func=chain.run,
        name="ContextPresenceJudge",
        description="Determines whether user input includes background context or is just a direct question."
    )

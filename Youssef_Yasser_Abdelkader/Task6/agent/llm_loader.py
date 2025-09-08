from langchain_community.llms import Ollama
from langchain_core.language_models.llms import LLM

def load_llm() -> LLM:
    return Ollama(model="llama3")

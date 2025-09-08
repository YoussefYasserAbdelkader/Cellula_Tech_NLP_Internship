import wikipedia
from langchain.tools import Tool

def simple_web_search(query: str) -> str:
    try:
        summary = wikipedia.summary(query, sentences=3)
        return summary
    except Exception as e:
        return f"Search failed: {e}"

WebSearchTool = Tool.from_function(
    func=simple_web_search,
    name="WebSearchTool",
    description="Searches the web (via Wikipedia) to retrieve missing context."
)

import os
from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def tavily_search(query: str) -> str:
    """Search the web using Tavily and return summarized results."""
    response = tavily.search(
        query=query,
        search_depth="advanced",
        max_results=5
    )
    results = [r["content"] for r in response["results"]]
    return "\n".join(results)

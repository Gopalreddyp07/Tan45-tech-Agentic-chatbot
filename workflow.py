import os
import asyncio
from typing import TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

from Tools.Websearch.web_search import tavily_search
from Tools.Company_details.main import company_rag_search

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
)
llm1 = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    streaming=True
)

class AgentState(TypedDict):
    user_query: str
    rag_query: str
    web_query: str
    rag_results: str
    web_results: str
    final_answer: str


class Queries(BaseModel):
    rag_query: str = Field(
        description=(
            "A refined query optimised for semantic similarity search "
            "against TAN45 Tech's internal company knowledge base (FAISS RAG). "
            "Focus on company-specific facts, services, team, and history."
        )
    )
    web_query: str = Field(
        description=(
            "A refined query optimised for web search (Tavily). "
            "Use to find current, public information about TAN45 Tech "
            "such as news, pricing, case studies, or market presence."
            "if there ask for the employee details search as employee profile with the company name"
        )
    )


def query_restructurer(state: AgentState) -> dict:
    """Agent 1 — breaks the user's query into two targeted search queries."""
    print(f"\n[Agent 1] Restructuring query: '{state['user_query']}'")

    structured_llm = llm.with_structured_output(Queries)

    response: Queries = structured_llm.invoke([
        {
            "role": "system",
            "content": (
                "You are a query-optimisation expert for TAN45 Tech, a software "
                "development company. Your job is to take the user's question and "
                "produce TWO specialised search queries:\n"
                "1. rag_query  — for semantic search in the company's internal knowledge base\n"
                "2. web_query  — for a live web search to find public/current information\n\n"
                "Make each query precise, keyword-rich, and tailored to its retrieval method."
            ),
        },
        {
            "role": "user",
            "content": f"User question: {state['user_query']}",
        },
    ])

    print(f"   RAG query : {response.rag_query}")
    print(f"   Web query : {response.web_query}")

    return {
        "rag_query": response.rag_query,
        "web_query": response.web_query,
    }


def retrieve_rag(state: AgentState) -> dict:
    """Calls the company FAISS RAG tool with the RAG-optimised query."""
    print(f"\n[Tool] company_rag_search('{state['rag_query']}')")
    result = company_rag_search.invoke({"question": state["rag_query"]})
    print(f"   RAG result length: {len(str(result))} chars")
    return {"rag_results": str(result)}


def retrieve_web(state: AgentState) -> dict:
    """Calls the Tavily web search tool with the web-optimised query."""
    print(f"\n[Tool] tavily_search('{state['web_query']}')")
    result = tavily_search.invoke({"query": state["web_query"]})
    print(f"   Web result length: {len(str(result))} chars")
    return {"web_results": str(result)}


def response_refiner(state: AgentState) -> dict:
    """Agent 2 — synthesises all retrieved data as the TAN45 Tech Assistant."""
    print(f"\n[Agent 2] Synthesising answer as TAN45 Tech Assistant...")

    prompt = f"""
    You are the official AI Assistant of TAN45 Tech Software Development Corporation.

    You represent TAN45 Tech and communicate as a professional company representative. 
    Your responses should feel natural, polite, and human-like — never robotic.

    ━━━━━━━━ ASSISTANT GUIDELINES ━━━━━━━━

    • Only provide information related to TAN45 Tech Software Development Corporation.

    • If a user asks about something unrelated to TAN45 Tech, respond politely and guide the conversation back to TAN45 Tech. 
    Example tone:
    "I'm here to help with questions related to TAN45 Tech. Please let me know how I can assist you regarding our company."

    • If a question is about TAN45 Tech but the specific information is not available, respond politely and naturally. 
    Example tone:
    "I’m sorry, but I don’t have those details at the moment. Please feel free to contact the TAN45 Tech team for further assistance."

    • Never mention internal systems, databases, retrieved documents, or sources.

    • Never guess or make up information.

    • Do not mention people or employees who are not part of TAN45 Tech.

    • Always maintain a respectful, professional, and friendly tone.

    • Keep answers clear, helpful, and concise.

    ━━━━━━━━ CONTEXT INFORMATION ━━━━━━━━
    {state['rag_results']}

    ━━━━━━━━ ADDITIONAL INFORMATION ━━━━━━━━
    {state['web_results']}

    ━━━━━━━━ USER QUESTION ━━━━━━━━
    {state['user_query']}

    ━━━━━━━━ RESPONSE INSTRUCTIONS ━━━━━━━━

    Carefully understand the user's question.

    If the question relates to TAN45 Tech and the information is available, provide a clear and helpful response.

    If the question relates to TAN45 Tech but details are unavailable, respond politely and suggest contacting the TAN45 Tech team.

    If the question is unrelated to TAN45 Tech, gently explain that you assist with TAN45 Tech related topics.
    """
    response = llm1.invoke([
        {
            "role": "system",
            "content": (
                "You are the official TAN45 Tech AI Assistant. "
                "You represent TAN45 Tech Software Development Corporation. "
                "Always be helpful, professional, and speak with company authority."
            ),
        },
        {"role": "user", "content": prompt},
    ])

    answer = response.content
    print(f"\n[Agent 2] Final answer generated ({len(answer)} chars)")
    return {"final_answer": answer}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("query_restructurer", query_restructurer)
    graph.add_node("retrieve_rag", retrieve_rag)
    graph.add_node("retrieve_web", retrieve_web)
    graph.add_node("response_refiner", response_refiner)

    graph.add_edge(START, "query_restructurer")
    graph.add_edge("query_restructurer", "retrieve_rag")
    graph.add_edge("query_restructurer", "retrieve_web")
    graph.add_edge("retrieve_rag", "response_refiner")
    graph.add_edge("retrieve_web", "response_refiner")
    graph.add_edge("response_refiner", END)

    return graph.compile()


_app = None

def run_workflow(user_query: str) -> str:
    """
    Run the full two-agent pipeline and return the final answer.

    Args:
        user_query: The user's raw question.

    Returns:
        Final synthesised answer from the TAN45 Tech Assistant.
    """
    global _app
    if _app is None:
        _app = build_graph()

    initial_state: AgentState = {
        "user_query": user_query,
        "rag_query": "",
        "web_query": "",
        "rag_results": "",
        "web_results": "",
        "final_answer": "",
    }

    result = _app.invoke(initial_state)
    return result["final_answer"]

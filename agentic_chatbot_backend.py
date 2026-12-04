
import os
import sqlite3
import math
import requests

from typing import Annotated
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_tavily import TavilySearch
from pydantic import BaseModel


# Load environment variables
load_dotenv()

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"


# Initialize LLM
llm = init_chat_model(
    "openai/gpt-oss-20b",
    model_provider="groq",
    reasoning_effort="low",
)


# ---------------- TOOLS ----------------

search_tool = TavilySearch(
    max_results=3,
    topic="general",
    search_depth="advanced"
)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Examples: 2+2, math.sqrt(16), 10*2
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed
        )

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a given symbol.
    Examples: AAPL, TSLA.
    """

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {"error": "Alpha Vantage API key is missing."}

    url = "https://www.alphavantage.co/query"

    try:
        response = requests.get(
            url,
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": api_key
            },
            timeout=15
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as e:
        return {"error": str(e)}


# Register tools
tools = [
    search_tool,
    calculator,
    get_stock_price
]


# Bind tools to LLM
llm_with_tools = llm.bind_tools(tools)


# ---------------- GRAPH STATE ----------------

class ChatState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------- GRAPH NODES ----------------

def chat_node(state: ChatState):

    response = llm_with_tools.invoke(state.messages)

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools)


# ---------------- SQLITE DATABASE ----------------

conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)


with conn:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS thread_metadata (
            thread_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def save_thread_title(thread_id: str, title: str) -> None:

    with conn:
        conn.execute(
            """
            INSERT INTO thread_metadata (thread_id, title)
            VALUES (?, ?)
            ON CONFLICT(thread_id)
            DO UPDATE SET title = excluded.title
            """,
            (thread_id, title)
        )


def get_all_threads() -> list[tuple[str, str]]:

    cursor = conn.execute(
        """
        SELECT thread_id, title
        FROM thread_metadata
        ORDER BY created_at ASC
        """
    )

    return cursor.fetchall()


# ---------------- CHECKPOINTER ----------------

checkpoint = SqliteSaver(conn)
checkpoint.setup()


# ---------------- BUILD GRAPH ----------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge("tools", "chat_node")


# Compile graph
chatbot = graph.compile(
    checkpointer=checkpoint
)

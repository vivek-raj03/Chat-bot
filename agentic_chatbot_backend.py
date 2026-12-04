import sqlite3
from typing import Annotated
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

load_dotenv()

llm = init_chat_model(
    "openai/gpt-oss-20b",
    model_provider="groq",
    reasoning_effort="low",
)


class ChatState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state.messages
    response = llm.invoke(messages)
    return {"messages": [response]}


# Connect to SQLite database
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)

# Create a table to persist thread IDs and their sidebar titles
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
    """Insert or update a thread's title in SQLite."""
    with conn:
        conn.execute(
            """
            INSERT INTO thread_metadata (thread_id, title)
            VALUES (?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title
            """,
            (thread_id, title),
        )


def get_all_threads() -> list[tuple[str, str]]:
    """Return all saved (thread_id, title) pairs ordered oldest to newest."""
    cursor = conn.execute(
        "SELECT thread_id, title FROM thread_metadata ORDER BY created_at ASC"
    )
    return cursor.fetchall()


# Initialize LangGraph SQLite checkpointer
checkpoint = SqliteSaver(conn)
checkpoint.setup()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpoint)

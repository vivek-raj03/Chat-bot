# Agentic Chatbot with LangGraph

A conversational AI web application built with **LangGraph**, **LangChain**, **Groq**, **SQLite**, and **Streamlit**. It supports real-time token streaming, multi-thread conversation management, automatic thread titling, and persistent chat history across reloads.

## Features

- **Streaming Responses**: Streams assistant replies in real time using `chatbot.stream(..., stream_mode="messages")` and `st.write_stream`.
- **Persistent Memory with SQLite**: Saves full LangGraph conversation checkpoints in `chatbot.db` via `SqliteSaver` so chat history survives page refreshes and app restarts.
- **Multi-Thread Sidebar**: Start new conversations with **NEW CHAT** or switch between previous threads from the sidebar. On reload, the app automatically resumes the most recent thread.
- **Automatic Thread Titles**: Generates a concise title (up to 30 characters) from the first message of each conversation and persists it in a `thread_metadata` SQLite table.

## Tech Stack

- **Orchestration**: [LangGraph](https://www.langchain.com/langgraph) (`StateGraph`, `SqliteSaver`)
- **LLM Integration**: [LangChain](https://www.langchain.com/) (`init_chat_model` with `langchain-groq`, configured for `openai/gpt-oss-20b` with `reasoning_effort="low"`)
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Database**: SQLite (`chatbot.db` — ignored by Git)
- **Validation & Config**: Pydantic, `python-dotenv`
- **Package Management**: `uv` (`pyproject.toml`, `uv.lock`) / `pip` (`requirements.txt`)

## Project Structure

```text
Chat-bot/
├── app.py                              # Streamlit UI, sidebar thread management, and response streaming
├── agentic_chatbot_backend.py          # LangGraph state graph, Groq LLM setup, and SQLite persistence
├── Resources/
│   └── chat-bot-workflow.ipynb         # Prototype notebook using LangGraph with MemorySaver
├── src/
│   └── chat_bot/
│       └── __init__.py                 # Package stub defined in pyproject.toml
├── pyproject.toml                      # Project metadata and dependencies (Python >= 3.13)
├── requirements.txt                    # Pip dependencies list
├── uv.lock                             # uv lockfile
├── .python-version                     # Python version (3.13)
└── .gitignore                          # Excludes .venv, .env, chatbot.db, and cache files
```

## How It Works

1. **Backend (`agentic_chatbot_backend.py`)**:
   - Defines `ChatState` (a Pydantic `BaseModel` holding a `messages` list using LangGraph's `add_messages` reducer).
   - Builds a `StateGraph(ChatState)` with a `chat_node` (`START -> chat_node -> END`) that invokes the Groq chat model.
   - Connects to `chatbot.db`, initializes the `thread_metadata` table (`thread_id`, `title`, `created_at`), and compiles the graph with `SqliteSaver`.
2. **Frontend (`app.py`)**:
   - Loads saved threads and titles from SQLite into `st.session_state` on startup.
   - Renders past messages for the active `thread_id` using `chatbot.get_state(...)`.
   - Streams new responses chunk-by-chunk (`AIMessageChunk`) and updates the sidebar title after the first user message.

## Setup & Installation

### Prerequisites

- **Python 3.13+**
- A **Groq API key** ([Groq Console](https://console.groq.com/))

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Chat-bot
```

### 2. Install dependencies

**Using `uv` (recommended):**

```bash
uv sync
```

**Or using `pip`:**

```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install langgraph-checkpoint-sqlite
```

> **Note:** `langgraph-checkpoint-sqlite` is specified in `pyproject.toml` and required by `agentic_chatbot_backend.py`, so be sure to install it if you use `requirements.txt`.

### 3. Configure environment variables

Create a `.env` file in the project root with your API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Running the Application

**With `uv`:**

```bash
uv run streamlit run app.py
```

**Or with your virtual environment activated:**

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (typically `http://localhost:8501`).

## Prototype Notebook

If you want to experiment with the underlying graph in isolation, check [Resources/chat-bot-workflow.ipynb](Resources/chat-bot-workflow.ipynb), which runs a minimal CLI loop backed by LangGraph's in-memory `MemorySaver`.

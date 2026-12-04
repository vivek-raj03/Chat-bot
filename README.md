# Agentic Chatbot with LangGraph

A tool-calling conversational AI web application built with **LangGraph**, **LangChain**, **Groq**, **SQLite**, and **Streamlit**. The assistant can reason, invoke external tools (web search, calculator, and live stock quotes), display step-by-step tool execution in the UI, and persist multi-thread chat history in SQLite.

## Features

- **Agentic Tool Calling**: Uses LangGraph's `ToolNode` and `tools_condition` loop so the model can decide when to call tools and synthesize the results:
  - **Web Search (`TavilySearch`)**: Searches the web with Tavily (`max_results=3`, `search_depth="advanced"`).
  - **Calculator (`calculator`)**: Evaluates math expressions (e.g., `2+2`, `math.sqrt(16)`, `10*2`) using a restricted Python `math` namespace.
  - **Stock Prices (`get_stock_price`)**: Fetches the latest stock quote (`GLOBAL_QUOTE`) for a ticker symbol (e.g., `AAPL`, `TSLA`) via the Alpha Vantage API.
- **Live Agent Status Updates**: Displays real-time execution steps inside an expandable Streamlit `st.status` container (thinking, tool invocations, tool completions, and final response generation) using `chatbot.stream(..., stream_mode="updates")`.
- **Persistent Memory with SQLite**: Stores LangGraph conversation checkpoints in `chatbot.db` via `SqliteSaver` so full chat history survives page refreshes and app restarts.
- **Multi-Thread Sidebar & Auto-Titles**: Create new chats with **➕ NEW CHAT** or switch between saved conversations in the sidebar. The first user message automatically generates a thread title (up to 30 characters) saved in the `thread_metadata` table, and reloads resume the most recent thread.

## Tech Stack

- **Orchestration**: [LangGraph](https://www.langchain.com/langgraph) (`StateGraph`, `ToolNode`, `tools_condition`, `SqliteSaver`)
- **LLM Integration**: [LangChain](https://www.langchain.com/) (`init_chat_model` with `langchain-groq`, configured for `openai/gpt-oss-20b` with `reasoning_effort="low"`)
- **Tools**: `langchain-tavily` (`TavilySearch`), Python `math`, `requests` (Alpha Vantage API)
- **Frontend**: [Streamlit](https://streamlit.io/) (`wide` layout)
- **Database**: SQLite (`chatbot.db` — ignored by Git)
- **Validation & Config**: Pydantic, `python-dotenv`
- **Package Management**: `uv` (`pyproject.toml`, `uv.lock`) / `pip` (`requirements.txt`)

## Project Structure

```text
Chat-bot/
├── app.py                              # Streamlit UI, sidebar threads, and live tool/status updates
├── agentic_chatbot_backend.py          # LangGraph agent, tools, Groq LLM setup, and SQLite persistence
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
   - Defines `ChatState` (a Pydantic `BaseModel` with `messages: Annotated[list[BaseMessage], add_messages]`).
   - Initializes the Groq LLM (`openai/gpt-oss-20b`) and binds the `tools` list (`search_tool`, `calculator`, `get_stock_price`). Note: LangSmith tracing is explicitly disabled (`LANGSMITH_TRACING=false`, `LANGCHAIN_TRACING_V2=false`).
   - Builds a `StateGraph(ChatState)` with `chat_node` and `tools` (`ToolNode`):
     - `START -> chat_node`
     - `chat_node` -> conditional edge via `tools_condition` (`tools` or end)
     - `tools -> chat_node`
   - Connects to `chatbot.db`, creates the `thread_metadata` table (`thread_id`, `title`, `created_at`), and compiles the graph with `SqliteSaver`.
2. **Frontend (`app.py`)**:
   - Loads saved threads and titles from SQLite into `st.session_state` on startup and resumes the latest thread.
   - Reconstructs past `HumanMessage` and `AIMessage` history via `chatbot.get_state(...)`.
   - Streams graph node updates (`"chat_node"` and `"tools"`) and renders tool call progress alongside the final assistant response.

## Setup & Installation

### Prerequisites

- **Python 3.13+**
- **Groq API key** ([Groq Console](https://console.groq.com/))
- **Tavily API key** ([Tavily](https://tavily.com/)) — for web search (`TavilySearch`)
- **Alpha Vantage API key** ([Alpha Vantage](https://www.alphavantage.co/)) — for `get_stock_price`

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

Create a `.env` file in the project root with your API keys:

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key_here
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

If you want to experiment with the minimal graph in isolation, check [Resources/chat-bot-workflow.ipynb](Resources/chat-bot-workflow.ipynb), which runs a basic CLI chat loop backed by LangGraph's in-memory `MemorySaver`.

import uuid
import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from agentic_chatbot_backend import (
    ChatState,
    chatbot,
    get_all_threads,
    save_thread_title,
)


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str, title: str = "New Chat") -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)
        st.session_state["thread_titles"][thread_id] = title
        save_thread_title(thread_id, title)


def reset_chat() -> None:
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    add_thread(st.session_state["thread_id"])


def generate_title_from_text(text: str, max_length: int = 30) -> str:
    """Create a clean, short title from the user's first message."""
    clean_text = " ".join(text.split())
    if len(clean_text) <= max_length:
        return clean_text
    return clean_text[:max_length].rsplit(" ", 1)[0] + "..."


def load_conversation(thread_id: str) -> list[dict]:
    thread_config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    state = chatbot.get_state(thread_config)
    messages = state.values.get("messages", [])

    formatted_messages = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            formatted_messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            formatted_messages.append({"role": "assistant", "content": msg.content})

    return formatted_messages


# Display the Title
st.title("Agentic Chatbot with LangGraph")

# Load saved threads from SQLite into session state on first load
if "chat_threads" not in st.session_state or "thread_titles" not in st.session_state:
    saved_threads = get_all_threads()
    st.session_state["chat_threads"] = [tid for tid, _ in saved_threads]
    st.session_state["thread_titles"] = {tid: title for tid, title in saved_threads}

if "thread_id" not in st.session_state:
    if st.session_state["chat_threads"]:
        # Resume the most recent thread on page refresh
        st.session_state["thread_id"] = st.session_state["chat_threads"][-1]
    else:
        st.session_state["thread_id"] = generate_thread_id()
        add_thread(st.session_state["thread_id"])

if "message_history" not in st.session_state:
    st.session_state["message_history"] = load_conversation(
        st.session_state["thread_id"]
    )

config: RunnableConfig = {
    "configurable": {"thread_id": st.session_state["thread_id"]}
}

# Sidebar setup
st.sidebar.title("My conversations")

if st.sidebar.button("NEW CHAT", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.divider()

# Render saved threads with meaningful titles
for thread_id in reversed(st.session_state["chat_threads"]):
    button_type = (
        "primary" if thread_id == st.session_state["thread_id"] else "secondary"
    )
    title = st.session_state["thread_titles"].get(thread_id, "New Chat")

    if st.sidebar.button(
        title,
        key=thread_id,
        type=button_type,
        use_container_width=True,
    ):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = load_conversation(thread_id)
        st.rerun()

# Render existing messages on screen
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
user_input = st.chat_input("Type your question here...")

if user_input:
    current_thread = st.session_state["thread_id"]

    # If this is the first message in the thread, update & persist its title
    if len(st.session_state["message_history"]) == 0:
        new_title = generate_title_from_text(user_input)
        st.session_state["thread_titles"][current_thread] = new_title
        save_thread_title(current_thread, new_title)

    # Show and save user message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    def stream_response():
        for message_chunk, _metadata in chatbot.stream(
            ChatState(messages=[HumanMessage(content=user_input)]),
            config=config,
            stream_mode="messages",
        ):
            if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                yield message_chunk.content

    with st.chat_message("assistant"):
        ai_reply = st.write_stream(stream_response())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_reply}
    )

    # Rerun once after the first message so the sidebar updates immediately
    if len(st.session_state["message_history"]) == 2:
        st.rerun()
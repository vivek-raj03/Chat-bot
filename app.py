import streamlit as st
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from agentic_chatbot_backend import chatbot, ChatState

CONFIG: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}

st.title("Agentic Chatbot with LangGraph")

# Initialize chat history in Streamlit session state
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Render existing messages on screen
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type your question here...")

if user_input:
    # Show and save user message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generator function to yield text tokens from LangGraph
    def stream_response():
        for message_chunk, _metadata in chatbot.stream(
            ChatState(messages=[HumanMessage(content=user_input)]),
            config=CONFIG,
            stream_mode="messages",
        ):
            # Only stream final AI text chunks (skip tool calls/reasoning metadata)
            if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                yield message_chunk.content

    # Stream AI response to UI and capture the full reply
    with st.chat_message("assistant"):
        ai_reply = st.write_stream(stream_response())

    # Save the complete AI response to history
    st.session_state["message_history"].append({"role": "assistant", "content": ai_reply})

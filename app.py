
import uuid
import streamlit as st

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)

from langchain_core.runnables import RunnableConfig

from agentic_chatbot_backend import (
    ChatState,
    chatbot,
    get_all_threads,
    save_thread_title,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic Chatbot with LangGraph")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(
    thread_id: str,
    title: str = "New Chat"
):

    if thread_id not in st.session_state["chat_threads"]:

        st.session_state["chat_threads"].append(thread_id)

        st.session_state["thread_titles"][thread_id] = title

        save_thread_title(thread_id, title)


def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()

    st.session_state["message_history"] = []

    add_thread(st.session_state["thread_id"])


def generate_title_from_text(
    text: str,
    max_length: int = 30
) -> str:

    clean_text = " ".join(text.split())

    if len(clean_text) <= max_length:
        return clean_text

    return clean_text[:max_length].rsplit(" ", 1)[0] + "..."


def load_conversation(thread_id: str) -> list[dict]:

    thread_config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = chatbot.get_state(thread_config)

    messages = state.values.get("messages", [])

    formatted_messages = []

    for msg in messages:

        if isinstance(msg, HumanMessage):

            formatted_messages.append({
                "role": "user",
                "content": msg.content
            })

        elif isinstance(msg, AIMessage) and msg.content:

            formatted_messages.append({
                "role": "assistant",
                "content": msg.content
            })

    return formatted_messages


def get_tool_label(tool_name: str) -> str:

    labels = {
        "tavily_search": "🔎 Searching the web using Tavily...",
        "calculator": "🧮 Calculating your answer...",
        "get_stock_price": "📈 Fetching stock market information..."
    }

    return labels.get(
        tool_name,
        f"⚙️ Executing {tool_name}..."
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if (
    "chat_threads" not in st.session_state
    or "thread_titles" not in st.session_state
):

    saved_threads = get_all_threads()

    st.session_state["chat_threads"] = [
        tid for tid, _ in saved_threads
    ]

    st.session_state["thread_titles"] = {
        tid: title for tid, title in saved_threads
    }


if "thread_id" not in st.session_state:

    if st.session_state["chat_threads"]:

        st.session_state["thread_id"] = (
            st.session_state["chat_threads"][-1]
        )

    else:

        st.session_state["thread_id"] = generate_thread_id()

        add_thread(st.session_state["thread_id"])


if "message_history" not in st.session_state:

    st.session_state["message_history"] = load_conversation(
        st.session_state["thread_id"]
    )


# --------------------------------------------------
# GRAPH CONFIG
# --------------------------------------------------

config: RunnableConfig = {
    "configurable": {
        "thread_id": st.session_state["thread_id"]
    }
}


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("💬 My Conversations")

if st.sidebar.button(
    "➕ NEW CHAT",
    use_container_width=True
):

    reset_chat()

    st.rerun()


st.sidebar.divider()


for thread_id in reversed(st.session_state["chat_threads"]):

    button_type = (
        "primary"
        if thread_id == st.session_state["thread_id"]
        else "secondary"
    )

    title = st.session_state["thread_titles"].get(
        thread_id,
        "New Chat"
    )

    if st.sidebar.button(
        title,
        key=thread_id,
        type=button_type,
        use_container_width=True
    ):

        st.session_state["thread_id"] = thread_id

        st.session_state["message_history"] = load_conversation(
            thread_id
        )

        st.rerun()


# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

user_input = st.chat_input(
    "Type your question here..."
)


if user_input:

    current_thread = st.session_state["thread_id"]

    # Update conversation title
    if len(st.session_state["message_history"]) == 0:

        new_title = generate_title_from_text(user_input)

        st.session_state["thread_titles"][current_thread] = new_title

        save_thread_title(current_thread, new_title)


    # Save user message
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)


    # --------------------------------------------------
    # ASSISTANT RESPONSE
    # --------------------------------------------------

    with st.chat_message("assistant"):

        response_container = st.empty()

        full_response = ""

        try:

            with st.status(
                "🤔 Thinking...",
                expanded=True
            ) as status:

                # IMPORTANT:
                # Pass ChatState instead of a dictionary.
                input_state = ChatState(
                    messages=[
                        HumanMessage(content=user_input)
                    ]
                )

                # Stream graph updates
                for event in chatbot.stream(
                    input_state,
                    config={
                        "configurable": {
                            "thread_id": current_thread
                        }
                    },
                    stream_mode="updates"
                ):

                    # ----------------------------------
                    # CHAT NODE
                    # ----------------------------------

                    if "chat_node" in event:

                        messages = event["chat_node"]["messages"]

                        for message in messages:

                            # Detect tool calls
                            if (
                                isinstance(message, AIMessage)
                                and message.tool_calls
                            ):

                                for tool_call in message.tool_calls:

                                    tool_name = tool_call["name"]

                                    status.update(
                                        label=get_tool_label(tool_name),
                                        state="running",
                                        expanded=True
                                    )

                                    st.write(
                                        f"🔧 Calling tool: `{tool_name}`"
                                    )


                            # Capture assistant response
                            elif (
                                isinstance(message, AIMessage)
                                and message.content
                            ):

                                full_response = message.content

                                status.update(
                                    label="✍️ Generating final response...",
                                    state="running",
                                    expanded=True
                                )

                                response_container.markdown(
                                    full_response
                                )


                    # ----------------------------------
                    # TOOL NODE
                    # ----------------------------------

                    if "tools" in event:

                        tool_messages = event["tools"]["messages"]

                        for tool_message in tool_messages:

                            if isinstance(tool_message, ToolMessage):

                                st.write(
                                    f"✅ Completed: `{tool_message.name}`"
                                )


                # ----------------------------------
                # FINAL ANSWER
                # ----------------------------------

                if not full_response:

                    full_response = "I couldn't generate a response."

                response_container.markdown(
                    full_response
                )

                status.update(
                    label="✅ Response completed",
                    state="complete",
                    expanded=False
                )


            # Save assistant message
            st.session_state["message_history"].append({
                "role": "assistant",
                "content": full_response
            })


        except Exception as e:

            st.error(f"Error: {str(e)}")


    # Update sidebar after first message
    if len(st.session_state["message_history"]) == 2:
        st.rerun()

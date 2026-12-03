from langgraph.graph import StateGraph, MessagesState, START, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from pydantic import BaseModel,Field
from dotenv import load_dotenv
from typing import Optional , Literal, Annotated
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import content

load_dotenv()

llm = init_chat_model(
    "openai/gpt-oss-20b",
    model_provider="groq",
    reasoning_effort="low",
)

class ChatState(BaseModel):
    messages: Annotated[list[BaseMessage],add_messages]


def chat_node(state: ChatState):
    # take user query from the state
    messages = state.messages
    response = llm.invoke(messages)
    return {'messages':[response]}


checkpoint = MemorySaver() # this is for Data persistency in RAM
graph= StateGraph(ChatState)

# add nodes 
graph.add_node('chat_node',chat_node)

# Add edges

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer=checkpoint)
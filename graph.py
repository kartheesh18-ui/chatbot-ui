#from Scripts.p1 import Reflection
#from typing import List, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, MessageGraph
from langchain_community.tools import TavilySearchResults
from wsgiref.validate import validator
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi import Query
from typing import Optional
from uuid import uuid4
import json
from dotenv import load_dotenv
import sqlite3

# from deeplake.core.tensor_link import update_shape

from google.genai.documents import Documents
from langchain.agents import AgentState
from langchain_classic.chains.question_answering.map_reduce_prompt import system_template
from langchain_classic.chains.summarize.map_reduce_prompt import prompt_template
from langchain_tavily import TavilySearch, TavilyResearch
#from numpy.ma.core import max_filler
from sys import meta_path
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from sqlalchemy.testing.suite.test_reflection import metadata
#from langchain_tavily import TavilyResearch
from typing import Annotated, TypedDict,Sequence, Literal
#from IPython.display import Image, display
#from langchain.schema import Document
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



#from chain import chain1, chain2
from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END, START, MessagesState
#from langchain.chains import LLMMathChain
from langchain_openai import ChatOpenAI
#from langchain.agents import tool, create_react_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
#from langchain_huggingface import HuggingFaceEmbeddings
import operator
import datetime
from langgraph.checkpoint.memory import MemorySaver
#from langchain_community.tools import TavilySearchResults
#from langchain_tavily import TavilySearch

from langgraph.types import Command, interrupt
#from langgraph_checkpoint_sqlite import SqliteSaver

#import sqlite3
#from langchain import hub
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from fastapi import FastAPI
from langchain_core.messages import AIMessageChunk
#from langchain.tools.retriever import create_retriever_tool
load_dotenv()
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

llm = ChatGroq(model="llama-3.1-8b-instant")
memory=MemorySaver()
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

print("GROQ KEY:", os.getenv("GROQ_API_KEY"))

#llm = ChatGroq(model="llama-3.1-8b-instant")



class BasicChatBot(TypedDict):
    messages: Annotated[list, add_messages]


search_tool = TavilySearchResults(max_results=2,description="Use ONLY for latest news, current events, or real-time information from internet."
)
tools = [search_tool]

llm = ChatGroq(model="llama-3.1-8b-instant")

llm_with_tools = llm.bind_tools(tools=tools)


def chatbot(state: BasicChatBot):
    system_prompt = SystemMessage(
        content="""
    You are a helpful chatbot.
    Use tools ONLY when real-time internet search is required.
    For normal conversation or memory questions, DO NOT use tools.
    """
    )

    messages = [system_prompt] + state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response],
    }


def tools_router(state: BasicChatBot):
    last_message = state["messages"][-1]

    if (hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0):
        return "tool_node"
    else:
        return END


tool_node = ToolNode(tools=tools)

graph = StateGraph(BasicChatBot)

graph.add_node("chatbot", chatbot)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("chatbot")

graph.add_conditional_edges("chatbot", tools_router)
graph.add_edge("tool_node", "chatbot")
config={"configurable":{"thread_id":"user_1"}}

chat_app = graph.compile(checkpointer=memory)
if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        if user_input in ["exit", "end"]:
            break
        else:
            result = chat_app.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config
            )
            print(result["messages"][-1].content)

app = FastAPI()

# Add CORS middleware with settings that match frontend requirements
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Type"],
)


def serialise_ai_message_chunk(chunk):
    if (isinstance(chunk, AIMessageChunk)):
        return chunk.content
    else:
        raise TypeError(
            f"Object of type {type(chunk).__name__} is not correctly formatted for serialisation"
        )


async def generate_chat_responses(message: str, checkpoint_id: Optional[str] = None):
    is_new_conversation = checkpoint_id is None

    if is_new_conversation:
        # Generate new checkpoint ID for first message in conversation
        new_checkpoint_id = str(uuid4())

        config = {
            "configurable": {
                "thread_id": new_checkpoint_id
            }
        }

        # Initialize with first message
        events = chat_app.astream_events(
            {"messages": [HumanMessage(content=message)]},
            version="v2",
            config=config
        )

        # First send the checkpoint ID
        yield f"data: {{\"type\": \"checkpoint\", \"checkpoint_id\": \"{new_checkpoint_id}\"}}\n\n"
    else:
        config = {
            "configurable": {
                "thread_id": checkpoint_id
            }
        }
        # Continue existing conversation
        events = chat_app.astream_events(
            {"messages": [HumanMessage(content=message)]},
            version="v2",
            config=config
        )

    async for event in events:
        event_type = event["event"]

        if event_type == "on_chat_model_stream":
            chunk_content = serialise_ai_message_chunk(event["data"]["chunk"])
            # Escape single quotes and newlines for safe JSON parsing
            safe_content = chunk_content.replace("'", "\\'").replace("\n", "\\n")

            yield f"data: {{\"type\": \"content\", \"content\": \"{safe_content}\"}}\n\n"

        elif event_type == "on_chat_model_end":
            # Check if there are tool calls for search
            tool_calls = event["data"]["output"].tool_calls if hasattr(event["data"]["output"], "tool_calls") else []
            search_calls = [call for call in tool_calls if call["name"] == "tavily_search_results_json"]

            if search_calls:
                # Signal that a search is starting
                search_query = search_calls[0]["args"].get("query", "")
                # Escape quotes and special characters
                safe_query = search_query.replace('"', '\\"').replace("'", "\\'").replace("\n", "\\n")
                yield f"data: {{\"type\": \"search_start\", \"query\": \"{safe_query}\"}}\n\n"

        elif event_type == "on_tool_end" and event["name"] == "tavily_search_results_json":
            # Search completed - send results or error
            output = event["data"]["output"]

            # Check if output is a list
            if isinstance(output, list):
                # Extract URLs from list of search results
                urls = []
                for item in output:
                    if isinstance(item, dict) and "url" in item:
                        urls.append(item["url"])

                # Convert URLs to JSON and yield them
                urls_json = json.dumps(urls)
                yield f"data: {{\"type\": \"search_results\", \"urls\": {urls_json}}}\n\n"

    # Send an end event
    yield f"data: {{\"type\": \"end\"}}\n\n"


@app.get("/chat_stream/{message}")
async def chat_stream(message: str, checkpoint_id: Optional[str] = Query(None)):
    return StreamingResponse(
        generate_chat_responses(message, checkpoint_id),
        media_type="text/event-stream"
    )



















# Step 3: Customer Analytics Team — Supervised Multi-Agent System
# ----------------------------------------------------------------
# Assembles a LangGraph supervisor that routes tasks across three
# specialized agents and coordinates their outputs:
#
#   Supervisor
#     ├── Product Expert      (RAG over product knowledge base)
#     ├── Business Intelligence Expert  (SQL + charting agent from step 2)
#     └── Marketing Email Writer        (drafts targeted email campaigns)
#
# The supervisor reads the conversation and decides which agent to invoke
# next until the task is complete (FINISH).
#
# Setup: add OPENAI_API_KEY to your .env file (see .env.example)

import os
import operator
from dotenv import load_dotenv
from typing import Annotated, Sequence, TypedDict
from pprint import pprint

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers.openai_functions import JsonOutputFunctionsParser
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph.graph import StateGraph, END

import importlib.util, os as _os
_spec = importlib.util.spec_from_file_location(
    "bi_agent",
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "02_business_intelligence_agent.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
create_business_intelligence_agent = _mod.create_business_intelligence_agent

load_dotenv()

LLM_MODEL = "gpt-4o-mini"
EMBEDDINGS_MODEL = "text-embedding-ada-002"
PATH_PRODUCTS_VECTORDB = "data/data-rag-product-information/products_clean.db"
PATH_TRANSACTIONS_DATABASE = "sqlite:///data/database-sql-transactions/leads_scored.db"

SUBAGENT_NAMES = ["Product_Expert", "Business_Intelligence_Expert", "Marketing_Email_Writer"]


def create_supervisor_agent(subagent_names: list, llm):
    """Route each conversation turn to the appropriate sub-agent or FINISH."""
    system_prompt = """You are a supervisor managing these workers: {subagent_names}

Each worker's role:
- Product_Expert: Explains product/course contents from the knowledge base. Does NOT write emails.
- Business_Intelligence_Expert: Queries the customer transactions database. Produces tables and charts.
- Marketing_Email_Writer: Drafts targeted marketing emails using data from the other agents.

Given the conversation so far, select the next worker to act, or FINISH when done.
"""
    route_options = ["FINISH"] + subagent_names
    function_def = {
        "name": "route",
        "description": "Select the next role.",
        "parameters": {
            "title": "route_schema",
            "type": "object",
            "properties": {"next": {"title": "Next", "anyOf": [{"enum": route_options}]}},
            "required": ["next"],
        },
    }
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Who should act next? Or FINISH? Options: {route_options}"),
    ]).partial(route_options=str(route_options), subagent_names=", ".join(subagent_names))

    return (
        prompt
        | llm.bind(functions=[function_def], function_call={"name": "route"})
        | JsonOutputFunctionsParser()
    )


def create_rag_agent(db_path: str, llm):
    """Build a history-aware RAG agent over a ChromaDB vector store."""
    embedding_function = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
    vectorstore = Chroma(embedding_function=embedding_function, persist_directory=db_path)
    retriever = vectorstore.as_retriever()

    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Given the chat history and latest user question, formulate a standalone question "
            "that can be understood without the chat history. Do NOT answer it."
        )),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using the retrieved context below. Say 'I don't know' if unsure.\n\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    return create_retrieval_chain(
        history_aware_retriever,
        create_stuff_documents_chain(llm, qa_prompt),
    )


def create_marketing_agent(llm):
    """Draft targeted marketing emails from product and customer data."""
    prompt = PromptTemplate(
        template="""You write compelling marketing emails. Your emails should:
1. List the target customer email addresses
2. Include an attention-grabbing subject line
3. Explain why the recommended product addresses the customer's goals
   (career advancement, portfolio building, salary increase, taking action)

INITIAL_USER_QUESTION: {initial_question}
CONTEXT: {chat_history}
""",
        input_variables=["initial_question", "chat_history"],
    )
    return prompt | llm | StrOutputParser()


def build_analytics_team(llm_model: str = LLM_MODEL):
    """Assemble the full supervised multi-agent team and return a compiled graph."""
    llm = ChatOpenAI(model=llm_model)

    supervisor_agent = create_supervisor_agent(SUBAGENT_NAMES, llm)

    rag_preprocessor_prompt = PromptTemplate(
        template="""Extract only the product/course-related part of this question.
Remove anything about emails, customers, or transactions.

User Input: {user_question}
""",
        input_variables=["user_question"],
    )
    rag_preprocessor = rag_preprocessor_prompt | llm | StrOutputParser()

    product_expert_agent = create_rag_agent(PATH_PRODUCTS_VECTORDB, llm)
    business_intelligence_agent = create_business_intelligence_agent(PATH_TRANSACTIONS_DATABASE, llm_model)
    marketing_agent = create_marketing_agent(llm)

    # --- Graph State ---
    class GraphState(TypedDict):
        messages: Annotated[Sequence[BaseMessage], operator.add]
        next: str

    def get_last_human_message(msgs):
        for msg in reversed(msgs):
            if isinstance(msg, HumanMessage):
                return msg
        return None

    def supervisor_node(state):
        result = supervisor_agent.invoke(state)
        return {"next": result["next"]}

    def product_expert_node(state):
        messages = state.get("messages")
        last_q = get_last_human_message(messages)
        question = rag_preprocessor.invoke({"user_question": last_q.content}) if last_q else ""
        result = product_expert_agent.invoke({"input": question, "chat_history": messages})
        return {"messages": [AIMessage(content=result["answer"], name="Product_Expert")]}

    def business_intelligence_node(state):
        messages = state.get("messages")
        last_q = get_last_human_message(messages)
        question = last_q.content if last_q else ""
        result = business_intelligence_agent.invoke({
            "user_question": question,
            "chat_history": messages,
        })
        return {
            "messages": [AIMessage(content=result["summary"], additional_kwargs=result, name="Business_Intelligence_Expert")]
        }

    def email_writer_node(state):
        messages = state.get("messages")
        last_q = get_last_human_message(messages)
        question = last_q.content if last_q else ""
        result = marketing_agent.invoke({"initial_question": question, "chat_history": messages})
        return {"messages": [AIMessage(content=result, name="Marketing_Email_Writer")]}

    # --- Build Graph ---
    workflow = StateGraph(GraphState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("Product_Expert", product_expert_node)
    workflow.add_node("Business_Intelligence_Expert", business_intelligence_node)
    workflow.add_node("Marketing_Email_Writer", email_writer_node)

    for member in SUBAGENT_NAMES:
        workflow.add_edge(member, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "Product_Expert": "Product_Expert",
            "Business_Intelligence_Expert": "Business_Intelligence_Expert",
            "Marketing_Email_Writer": "Marketing_Email_Writer",
            "FINISH": END,
        },
    )
    workflow.set_entry_point("supervisor")
    return workflow.compile()


if __name__ == "__main__":
    app = build_analytics_team()

    question = "What products are available and which ones are open for enrollment?"
    result = app.invoke(
        input={"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": 10},
    )
    pprint(result["messages"][-1].content)

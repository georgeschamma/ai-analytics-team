# Step 2: Business Intelligence Agent
# -------------------------------------
# A LangGraph-powered agent that answers natural language questions about a
# SQL database. Routes each question to either a table or a Plotly chart,
# then summarizes the result in plain business language.
#
# Architecture:
#   User Question
#     → Routing Preprocessor (strips chart/table intent, formats for SQL)
#     → SQL Generator (LLM writes SQLite query)
#     → DataFrame Converter (runs query on DB)
#     → [Chart path] Chart Instructor → Chart Generator (Plotly via Python REPL)
#     → [Table path] Summarizer
#
# Setup: add OPENAI_API_KEY to your .env file (see .env.example)

import os
import ast
import json
import re
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from pprint import pprint

from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser, BaseOutputParser
from langchain_community.utilities import SQLDatabase
from langchain.chains import create_sql_query_chain
from langchain_core.tools import tool
from langchain_experimental.utilities import PythonREPL
from langgraph.graph import END, StateGraph

import pandas as pd
import sqlalchemy as sql
import plotly.io as pio

load_dotenv()

PATH_DB = "sqlite:///data/database-sql-transactions/leads_scored.db"
LLM_MODEL = "gpt-4o-mini"


def extract_sql_code(text: str) -> str | None:
    """Extract SQL code from LLM output wrapped in ```sql``` or bare text."""
    match = re.search(r"```sql(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"SQLQuery:\s*(.*)", text)
    if match:
        return match.group(1).strip()
    return None


class SQLOutputParser(BaseOutputParser):
    def parse(self, text: str) -> str:
        sql = extract_sql_code(text)
        return sql if sql is not None else text


def create_business_intelligence_agent(db_path: str = PATH_DB, llm_model: str = LLM_MODEL):
    """
    Build and return a compiled LangGraph business intelligence agent.

    The agent:
    1. Routes questions (chart vs table, formats for SQL)
    2. Generates and runs a SQL query
    3. Produces either a Plotly chart or a plain-language summary
    """
    llm = ChatOpenAI(model=llm_model)

    # --- Routing Preprocessor ---
    routing_prompt = PromptTemplate(
        template="""You route questions to a SQL agent and decide output format.

From the question, remove any chart/table formatting instructions and extract only the
SQL-relevant part as 'formatted_user_question_sql_only'.

Also determine whether the user wants a 'chart' or 'table'. Default to 'table' if unclear.

Return JSON: {{"formatted_user_question_sql_only": "...", "routing_preprocessor_decision": "chart|table"}}

QUESTION: {initial_question}
""",
        input_variables=["initial_question"],
    )
    routing_preprocessor = routing_prompt | llm | JsonOutputParser()

    # --- SQL Generator ---
    db = SQLDatabase.from_uri(db_path)
    sql_engine = sql.create_engine(db_path)

    prompt_sqlite = PromptTemplate(
        input_variables=["input", "table_info", "top_k"],
        template="""You are a SQLite expert. Write a syntactically correct SQLite query to answer the question.
Do not use a LIMIT clause with {top_k} unless the user specifies one.
Return SQL in ```sql ``` format. Only return a single query.
Never query all columns — select only what's needed. Wrap column names in double quotes.
Use date('now') for today's date.

Tables:
{table_info}

Question: {input}
""",
    )
    sql_generator = (
        create_sql_query_chain(llm=llm, db=db, k=int(1e7), prompt=prompt_sqlite)
        | SQLOutputParser()
    )

    # --- Chart Instructor + Generator ---
    chart_instructor_prompt = PromptTemplate(
        template="""You instruct a chart generator agent. Given the user question and data,
specify the Plotly chart type, title, axis labels, and styling.

Use plotly_white template, color #3381ff for bars/lines, base font size 8.8.

USER QUESTION: {question}
DATA: {data}

Return: CHART GENERATOR INSTRUCTIONS: <instructions>
""",
        input_variables=["question", "data"],
    )
    chart_instructor = chart_instructor_prompt | llm | StrOutputParser()

    repl = PythonREPL()

    @tool
    def python_repl(code: Annotated[str, "Python code to execute for chart generation."]):
        """Execute Python code to generate a Plotly chart."""
        try:
            return repl.run(code)
        except BaseException as e:
            return f"Failed to execute. Error: {repr(e)}"

    chart_generator_prompt = PromptTemplate(
        template="""You generate Plotly charts from data. Use plotly or plotly.express.
Convert input data dict to a DataFrame first.
Store output as: fig_json = pio.to_json(fig); fig_dict = json.loads(fig_json); print(fig_dict)

Do not use color_discrete_map. For line plots, update traces for line width.

CHART INSTRUCTIONS: {chart_instructions}
INPUT DATA: {data}
""",
        input_variables=["chart_instructions", "data"],
    )
    tools = [python_repl]
    chart_generator = (
        chart_generator_prompt.partial(tool_names=", ".join([t.name for t in tools]))
        | llm.bind_tools(tools)
    )

    # --- Summarizer ---
    summarizer_prompt = PromptTemplate(
        template="""Summarize these business intelligence results in plain language a non-technical
manager can understand. Use tables over bullet points where possible. Be concise.

RESULTS: {results}
""",
        input_variables=["results"],
    )
    summarizer = summarizer_prompt | llm | StrOutputParser()

    # --- LangGraph State ---
    class GraphState(TypedDict):
        user_question: str
        chat_history: list
        formatted_user_question_sql_only: str
        sql_query: str
        data: dict
        routing_preprocessor_decision: str
        chart_generator_instructions: str
        chart_plotly_code: str
        chart_plotly_json: dict
        chart_plotly_error: bool
        summary: str

    def preprocess_routing(state):
        response = routing_preprocessor.invoke({
            "initial_question": state.get("user_question"),
        })
        return {
            "formatted_user_question_sql_only": response["formatted_user_question_sql_only"],
            "routing_preprocessor_decision": response["routing_preprocessor_decision"],
        }

    def generate_sql(state):
        question = state.get("formatted_user_question_sql_only") or state.get("user_question")
        return {"sql_query": sql_generator.invoke({"question": question})}

    def convert_dataframe(state):
        query = state.get("sql_query").rstrip("'")
        with sql_engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return {"data": dict(df)}

    def decide_chart_or_table(state):
        return "chart" if state.get("routing_preprocessor_decision") == "chart" else "table"

    def instruct_chart_generator(state):
        instructions = chart_instructor.invoke({
            "question": state.get("user_question"),
            "data": state.get("data"),
        })
        return {"chart_generator_instructions": instructions}

    def generate_chart(state):
        response = chart_generator.invoke({
            "chart_instructions": state.get("chart_generator_instructions"),
            "data": state.get("data"),
        })
        response_dict = dict(response)
        tool_calls = response_dict.get("tool_calls") or []
        invalid_calls = response_dict.get("invalid_tool_calls") or []
        if tool_calls:
            code = tool_calls[0]["args"]["code"]
        elif invalid_calls:
            code = invalid_calls[0]["args"]
        else:
            return {"chart_plotly_code": "", "chart_plotly_json": None, "chart_plotly_error": True}

        result = repl.run(code)
        chart_plotly_error = "error" in result[:40].lower()

        if not chart_plotly_error:
            try:
                result_dict = ast.literal_eval(result)
                pio.from_json(json.dumps(result_dict))
            except Exception:
                chart_plotly_error = True

        return {
            "chart_plotly_code": code,
            "chart_plotly_json": result,
            "chart_plotly_error": chart_plotly_error,
        }

    def summarize_results(state):
        return {"summary": summarizer.invoke({"results": dict(state)})}

    # --- Build Graph ---
    workflow = StateGraph(GraphState)
    workflow.add_node("preprocess_routing", preprocess_routing)
    workflow.add_node("generate_sql", generate_sql)
    workflow.add_node("convert_dataframe", convert_dataframe)
    workflow.add_node("instruct_chart_generator", instruct_chart_generator)
    workflow.add_node("generate_chart", generate_chart)
    workflow.add_node("summarizer", summarize_results)

    workflow.set_entry_point("preprocess_routing")
    workflow.add_edge("preprocess_routing", "generate_sql")
    workflow.add_edge("generate_sql", "convert_dataframe")
    workflow.add_conditional_edges(
        "convert_dataframe",
        decide_chart_or_table,
        {"chart": "instruct_chart_generator", "table": "summarizer"},
    )
    workflow.add_edge("instruct_chart_generator", "generate_chart")
    workflow.add_edge("generate_chart", "summarizer")
    workflow.add_edge("summarizer", END)

    return workflow.compile()


if __name__ == "__main__":
    agent = create_business_intelligence_agent()

    question = "Which 5 customers have the highest purchase probability? Return a table."
    result = agent.invoke({"user_question": question, "chat_history": []})
    pprint(result["summary"])

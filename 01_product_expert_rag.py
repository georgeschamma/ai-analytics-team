# Step 1: Build the Product Expert RAG Agent
# -------------------------------------------
# Scrapes product/course web pages, cleans the content, builds a ChromaDB
# vector store, and demonstrates retrieval-augmented generation (RAG)
# on the resulting knowledge base.
#
# Setup: add OPENAI_API_KEY to your .env file (see .env.example)

import os
import re
import joblib
from dotenv import load_dotenv
from pprint import pprint

from langchain.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import pandas as pd

load_dotenv()

OPENAI_LLM = "gpt-4o-mini"
OPENAI_EMBEDDING = "text-embedding-3-large"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
DB_PATH_CHUNKED = "data/data-rag-product-information/products_recursive.db"
DB_PATH_FULL = "data/data-rag-product-information/products_clean.db"


def clean_text(text: str) -> str:
    """Normalize whitespace and extract relevant lines from scraped HTML content."""
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\xa0", " ")

    lines = text.split("\n")
    relevant = [
        line.strip()
        for line in lines
        if any(kw in line for kw in ["data scientist", "promotion", "salary", "testimonial", "course", "learn"])
    ]
    return "\n".join(relevant) if relevant else text


def load_and_clean_documents(csv_path: str = "data/data-rag-product-information/products.csv"):
    """Scrape product pages from URLs in the CSV, clean, and return documents."""
    df = pd.read_csv(csv_path)
    loader = WebBaseLoader(df["website"].tolist())
    documents = loader.load()

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    return documents


def build_vector_databases():
    """
    Build two ChromaDB stores from product documents:
    - Chunked (RecursiveCharacterTextSplitter) — better for targeted retrieval
    - Full documents — better for long-context answers
    """
    # Load pre-scraped documents from joblib cache (avoids re-scraping)
    documents = joblib.load("data/data-rag-product-information/products.pkl")

    embedding_function = OpenAIEmbeddings(model=OPENAI_EMBEDDING)

    # Chunked vector store
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    Chroma.from_documents(chunks, embedding=embedding_function, persist_directory=DB_PATH_CHUNKED)
    print(f"Chunked DB built: {len(chunks)} chunks → {DB_PATH_CHUNKED}")

    # Full-document vector store
    Chroma.from_documents(documents, embedding=embedding_function, persist_directory=DB_PATH_FULL)
    print(f"Full-doc DB built: {len(documents)} docs → {DB_PATH_FULL}")


def create_rag_chain(db_path: str = DB_PATH_FULL):
    """Build a simple RAG chain from an existing ChromaDB vector store."""
    embedding_function = OpenAIEmbeddings(model=OPENAI_EMBEDDING)
    vectorstore = Chroma(embedding_function=embedding_function, persist_directory=db_path)
    retriever = vectorstore.as_retriever()

    template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)
    model = ChatOpenAI(model=OPENAI_LLM, temperature=0.7)

    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )


if __name__ == "__main__":
    # Build DBs first (only needed once)
    # build_vector_databases()

    rag_chain = create_rag_chain()

    query = "What products are available and which ones are open for enrollment?"
    print("=== RAG Answer ===")
    result = rag_chain.invoke(query)
    pprint(result)

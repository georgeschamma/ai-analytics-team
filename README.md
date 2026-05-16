# AI Customer Analytics Team

A supervised multi-agent system that answers complex business questions requiring collaboration
across three specialized AI agents. Ask it to analyze customers, summarize product knowledge,
and draft targeted marketing campaigns — all in a single conversational interface.

![Architecture](img/ai-bootcamp-project-03.jpg)

---

## How It Works

```
User Question
  → Supervisor (LangGraph router)
      ├── Product Expert      (RAG over product knowledge base)
      ├── BI Expert           (NL → SQL → table or Plotly chart)
      └── Email Writer        (drafts targeted campaigns)
```

The **Supervisor** reads the conversation and decides which agent to invoke next.
Each agent responds back to the supervisor, which continues routing until the task is complete.

### Example question that uses all three agents:
> *"Find the top 20 subscribers ranked by purchase probability who haven't bought anything yet.
> Brief the Product Expert on our premium offering. Have the Email Writer draft a campaign."*

---

## Stack

- **LangGraph** — supervisor + agent orchestration
- **LangChain** — RAG chain, SQL chain, history-aware retrieval
- **ChromaDB** — vector store for product knowledge base
- **OpenAI** — embeddings + GPT-4o-mini/GPT-4o
- **SQLite** — customer transactions database
- **Plotly** — dynamic chart generation via Python REPL
- **Streamlit** — chat interface

---

## Setup

**1. Clone and install**
```bash
git clone https://github.com/georgeschamma/ai-analytics-team.git
cd ai-analytics-team
pip install -r requirements.txt
```

**2. Add your API key**
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

**3. Build the product knowledge base** (first run only)
```bash
python 01_product_expert_rag.py
```

**4. Run the app**
```bash
streamlit run app.py
```

---

## Project Structure

```
ai-analytics-team/
├── app.py                              # Streamlit chat app (main entry point)
├── 01_product_expert_rag.py            # Build RAG vector store from product pages
├── 02_business_intelligence_agent.py   # BI agent: SQL generation + Plotly charts
├── 03_analytics_team.py                # Assemble the full supervised agent team
├── data/
│   ├── data-rag-product-information/
│   │   ├── products.csv                # Product URLs and metadata
│   │   └── products.pkl                # Pre-scraped product page content
│   └── database-sql-transactions/
│       └── leads_scored.db             # Customer transactions SQLite database
├── .env.example
└── requirements.txt
```

---

## Security Note

The BI Expert uses a Python REPL (`langchain_experimental.utilities.PythonREPL`) to execute LLM-generated Plotly code. This is intentional for chart generation but means arbitrary Python code runs locally. Run only in a trusted environment — do not expose the app publicly without sandboxing.

---

## Example Prompts

- *"What products are available and which are open for enrollment?"*
- *"Show me the top 10 customers by revenue. Make a bar chart."*
- *"Which customers haven't purchased anything yet? Target the top 20 by lead score."*
- *"Find subscribers with the highest purchase probability and draft an email campaign."*

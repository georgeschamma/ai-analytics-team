import sqlite3
import time
import streamlit as st
import pandas as pd
import plotly.express as px

DB_PATH = "data/database-sql-transactions/leads_scored.db"

st.set_page_config(page_title="AI Customer Analytics Team", page_icon="🤖")
st.title("AI Customer Analytics Team")

with st.expander("Meet the team (click to expand)"):
    st.markdown("""
**Supervisor** routes your question to the right specialist:

- **Product Expert** — answers questions about products using a RAG knowledge base
- **BI Expert** — queries the customer transactions database, returns tables or charts
- **Email Writer** — drafts targeted marketing emails using insights from the other agents

**Example multi-agent question:**
> *"Find the top 20 subscribers by purchase probability who haven't bought anything yet.
> Brief the Product Expert on our premium offering. Have the Email Writer draft a campaign."*
""")

st.info(
    "**Demo Mode** — This app showcases a supervised multi-agent system. "
    "The BI Expert runs live SQL queries against real customer data. "
    "Select an example question from the sidebar.",
    icon="🤖",
)


def run_sql(query: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


SCENARIOS = {
    "What products are available and which are open for enrollment?": {
        "agents": ["Product_Expert"],
        "response": """\
**Product Expert:**

Here's an overview of our current course catalog:

**Flagship Bundles (Most Popular)**
| Bundle | Price |
|---|---|
| 4-Course Bundle: ML + Web Apps (R-Track) | $2,500 one-time / $241/mo |
| 5-Course Bundle: ML + Web Apps + Time Series | $3,000 one-time / $275/mo |

**Individual Courses**
| Course | Description | Price |
|---|---|---|
| DS4B 101-R | Business Analysis with R — Foundations | $600 |
| DS4B 102-R | Shiny Web Applications (Intermediate) | $600 |
| DS4B 201-R | Data Science For Business with R | $700 |
| DS4B 202A-R | Shiny Developer with AWS | $700 |
| DS4B 203-R | High-Performance Time Series Forecasting | $700 |

**Entry Point**
- *Jumpstart with R* — $25 (beginner intro)
- *Learning Labs Pro* — $49/month (community + live sessions)

All courses are currently open for enrollment with flexible payment options available.
""",
        "chart": None,
    },

    "Show me the top 10 leads by purchase probability. Make a chart.": {
        "agents": ["Business_Intelligence_Expert"],
        "sql": """
            SELECT user_full_name, user_email, country_code,
                   ROUND(p1 * 100, 1) as purchase_probability_pct,
                   made_purchase
            FROM leads_scored
            WHERE made_purchase = 0
            ORDER BY p1 DESC
            LIMIT 10
        """,
        "response_template": "**Business Intelligence Expert:**\n\nHere are the top 10 leads ranked by purchase probability:",
        "chart_type": "bar",
        "chart_x": "user_full_name",
        "chart_y": "purchase_probability_pct",
        "chart_title": "Top 10 Leads by Purchase Probability (%)",
    },

    "Find the top 20 non-purchasers by lead score. Brief the Product Expert on our premium bundle. Draft an email campaign.": {
        "agents": ["Business_Intelligence_Expert", "Product_Expert", "Marketing_Email_Writer"],
        "sql": """
            SELECT user_full_name, user_email, country_code,
                   ROUND(p1 * 100, 1) as purchase_probability_pct
            FROM leads_scored
            WHERE made_purchase = 0
            ORDER BY p1 DESC
            LIMIT 20
        """,
        "product_response": """\
**Product Expert:**

The recommended product for this segment is the **5-Course Bundle — Machine Learning + Web Apps + Time Series** ($3,000 one-time, or $275/month over 12 months).

This bundle covers the full data science stack:
1. **DS4B 101-R** — Business Analysis foundations with R
2. **DS4B 102-R** — Shiny web application development
3. **DS4B 201-R** — Advanced ML for business decisions
4. **DS4B 202A-R** — Production deployment with AWS
5. **DS4B 203-R** — Time series forecasting (high demand skill)

This is the most comprehensive path and highest-value offer in the catalog. Ideal for leads with a high purchase probability who haven't committed yet — they need to see the full career ROI.
""",
        "email_response": """\
**Marketing Email Writer:**

---

**Subject:** Your shortcut to data science fluency (and we ranked you #1)

Hi {{First Name}},

Our system flagged you as one of the top candidates in our community who hasn't yet taken the leap into our full curriculum.

That tells us one thing: you're serious about data science, but something's holding you back.

Here's what our most successful students say made the difference:

**They stopped learning in isolation.** The 5-Course Bundle gives you a structured path from raw R programming all the way to deploying production ML models on AWS — with live support from instructors who've done it in real companies.

**What's inside:**
✅ Business Analysis with R (foundations that stick)
✅ Shiny web apps (make your work visible to leadership)
✅ Machine learning for business decisions (the real stuff)
✅ AWS deployment (rare, in-demand skill)
✅ Time series forecasting (highest employer demand right now)

We're offering flexible monthly payments starting at $275/month.

**Is this the right time?** Reply and I'll send you the full breakdown.

[Your Name]
Business-Science University

---
""",
    },
}

EXAMPLE_QUESTIONS = list(SCENARIOS.keys())

# Sidebar
st.sidebar.header("Example Questions")
for q in EXAMPLE_QUESTIONS:
    if st.sidebar.button(q, use_container_width=True, key=f"btn_{q[:30]}"):
        st.session_state["pending_question"] = q

# Chat state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "How can I help? Ask about products, customers, or campaigns."}
    ]
if "charts" not in st.session_state:
    st.session_state.charts = []
if "tables" not in st.session_state:
    st.session_state.tables = []

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "chart_idx" in msg:
            st.plotly_chart(st.session_state.charts[msg["chart_idx"]])
        if "table_idx" in msg:
            st.dataframe(st.session_state.tables[msg["table_idx"]])

pending = st.session_state.pop("pending_question", None)
typed = st.chat_input("Ask the analytics team...")
question = pending or typed

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)

    scenario = SCENARIOS.get(question)

    if scenario is None:
        fallback = (
            "In the live version, the Supervisor agent would route this question to the appropriate "
            "specialist. Try one of the example questions in the sidebar to see the full multi-agent workflow."
        )
        st.session_state.messages.append({"role": "assistant", "content": fallback})
        st.chat_message("assistant").write(fallback)

    else:
        agents = scenario["agents"]
        with st.spinner(f"Supervisor routing to: {', '.join(agents)}..."):
            time.sleep(0.6)

        st.chat_message("assistant").write(f"**Supervisor → routing to: {', '.join(agents)}**")
        st.session_state.messages.append({"role": "assistant", "content": f"**Supervisor → routing to: {', '.join(agents)}**"})

        # Single-agent: Product Expert
        if agents == ["Product_Expert"]:
            time.sleep(0.4)
            msg = {"role": "assistant", "content": scenario["response"]}
            st.session_state.messages.append(msg)
            st.chat_message("assistant").write(scenario["response"])

        # Single-agent: BI Expert with real SQL
        elif agents == ["Business_Intelligence_Expert"]:
            with st.spinner("BI Expert running SQL query..."):
                time.sleep(0.5)
                df = run_sql(scenario["sql"])

            header = scenario["response_template"]
            table_idx = len(st.session_state.tables)
            st.session_state.tables.append(df)

            fig = px.bar(
                df,
                x=scenario["chart_x"],
                y=scenario["chart_y"],
                title=scenario["chart_title"],
                color=scenario["chart_y"],
                color_continuous_scale="Blues",
            )
            fig.update_layout(xaxis_tickangle=-30, showlegend=False)
            chart_idx = len(st.session_state.charts)
            st.session_state.charts.append(fig)

            msg = {"role": "assistant", "content": header, "table_idx": table_idx, "chart_idx": chart_idx}
            st.session_state.messages.append(msg)
            with st.chat_message("assistant"):
                st.write(header)
                st.dataframe(df)
                st.plotly_chart(fig)

        # Multi-agent scenario
        else:
            # Step 1: BI Expert
            with st.spinner("BI Expert querying database..."):
                time.sleep(0.5)
                df = run_sql(scenario["sql"])

            bi_header = "**Business Intelligence Expert:**\n\nHere are the top 20 non-purchasers ranked by purchase probability:"
            table_idx = len(st.session_state.tables)
            st.session_state.tables.append(df)
            msg = {"role": "assistant", "content": bi_header, "table_idx": table_idx}
            st.session_state.messages.append(msg)
            with st.chat_message("assistant"):
                st.write(bi_header)
                st.dataframe(df)

            # Step 2: Product Expert
            time.sleep(0.4)
            prod_msg = {"role": "assistant", "content": scenario["product_response"]}
            st.session_state.messages.append(prod_msg)
            st.chat_message("assistant").write(scenario["product_response"])

            # Step 3: Email Writer
            time.sleep(0.4)
            email_msg = {"role": "assistant", "content": scenario["email_response"]}
            st.session_state.messages.append(email_msg)
            st.chat_message("assistant").write(scenario["email_response"])

            st.chat_message("assistant").write("**Supervisor → FINISH** ✅")
            st.session_state.messages.append({"role": "assistant", "content": "**Supervisor → FINISH** ✅"})

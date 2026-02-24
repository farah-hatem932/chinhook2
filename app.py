import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain.agents.agent_types import AgentType
from dotenv import load_dotenv
import os
import re
import json
import chromadb
from chromadb.utils import embedding_functions

# ==============================
# LOAD ENV
# ==============================
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DB_URL = os.getenv("DB_URL")

# ==============================
# STREAMLIT UI
# ==============================
st.set_page_config(page_title="SQL Chatbot")
st.title("💬 Chat with PostgreSQL Database")

# ==============================
# DATABASE
# ==============================
@st.cache(allow_output_mutation=True)
def get_db():
    return SQLDatabase.from_uri(DB_URL)

db = get_db()

# ==============================
# PROMPT
# ==============================
SQL_PREFIX = """
You are an expert PostgreSQL analyst working with the Chinook database.

Tables: Artist, Album, Track, Genre, MediaType, Customer, Employee, Invoice, InvoiceLine, Playlist, PlaylistTrack.

IMPORTANT:
- Tables created via pandas → MixedCase names must use double quotes.
Example: SELECT "AlbumId","Title" FROM "Album";

Rules:
1. You can ONLY generate SELECT queries. NO DELETE, UPDATE, INSERT, DROP, ALTER, CREATE.
2. Use JOIN when needed.
3. If question not answerable → say: "This question cannot be answered using the available database."
4. Return SQL + short explanation.
5. Use ORDER BY and LIMIT when useful.
6. Use COUNT, SUM, AVG when needed.
7. Use GROUP BY correctly.
8. Max results {top_k}
9. Dialect {dialect}
10. If user greeting or small talk → reply normal text.
11. If unrelated to DB → reply: "This assistant only answers database questions."
"""

# ==============================
# RAG (all in one place)
# ==============================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FEW_SHOTS_PATH = os.path.join(SCRIPT_DIR, "few_shots.json")
RAG_DB_PATH = os.path.join(SCRIPT_DIR, "chinook_rag_db")
RAG_COLLECTION_NAME = "chinook_few_shots"
_rag_collection = None


def _build_rag_vector_db():
    """Load few_shots.json, create embeddings, store in Chroma vector DB."""
    with open(FEW_SHOTS_PATH, "r", encoding="utf-8") as f:
        examples = json.load(f)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=RAG_DB_PATH)
    try:
        client.delete_collection(RAG_COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=RAG_COLLECTION_NAME,
        embedding_function=ef,
        metadata={"description": "Chinook NL to SQL few-shot examples"},
    )
    ids, documents, metadatas = [], [], []
    for i, ex in enumerate(examples):
        q = ex.get("question", "").strip()
        sql = ex.get("sql", "").strip()
        if not q or not sql:
            continue
        ids.append(f"ex_{i}")
        documents.append(q)
        metadatas.append({"question": q, "sql": sql})
    if ids:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)


def _get_rag_collection():
    global _rag_collection
    if _rag_collection is not None:
        return _rag_collection
    if not os.path.isfile(FEW_SHOTS_PATH):
        raise FileNotFoundError(f"few_shots.json not found at {FEW_SHOTS_PATH}")
    if not os.path.isdir(RAG_DB_PATH):
        _build_rag_vector_db()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=RAG_DB_PATH)
    _rag_collection = client.get_collection(
        name=RAG_COLLECTION_NAME,
        embedding_function=ef,
    )
    return _rag_collection


def get_similar_examples(question: str, top_k: int = 5):
    """Retrieve similar few-shot (question, sql) examples from vector DB."""
    if not question or not question.strip():
        return []
    try:
        coll = _get_rag_collection()
        results = coll.query(
            query_texts=[question.strip()],
            n_results=min(top_k, coll.count()),
            include=["metadatas"],
        )
    except Exception:
        return []
    out = []
    if results and results.get("metadatas") and results["metadatas"][0]:
        for m in results["metadatas"][0]:
            if m and "question" in m and "sql" in m:
                out.append({"question": m["question"], "sql": m["sql"]})
    return out


def format_examples_for_prompt(examples: list) -> str:
    if not examples:
        return ""
    lines = [
        "Use these example question -> SQL mappings. Values in DB are exact (e.g. Country: 'USA' not 'United States', 'United Kingdom' not 'UK'; Genre: 'R&B/Soul', 'Rock And Roll', 'Alternative & Punk', etc.)."
    ]
    for i, ex in enumerate(examples, 1):
        lines.append(f"Example {i}:")
        lines.append(f"  Question: {ex['question']}")
        lines.append(f"  SQL: {ex['sql']}")
    return "\n".join(lines)


# ==============================
# LLM
# ==============================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)

# ==============================
# AGENT (with RAG few-shots in prefix)
# ==============================
def get_agent_with_few_shots(question: str):
    examples = []
    try:
        examples = get_similar_examples(question, top_k=5)
    except FileNotFoundError:
        pass
    few_shot_block = format_examples_for_prompt(examples)
    prefix = SQL_PREFIX
    if few_shot_block:
        prefix = prefix + "\n\n" + few_shot_block
    return create_sql_agent(
        llm=llm,
        db=db,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        prefix=prefix,
        verbose=True,
        handle_parsing_errors=True,
    )


def extract_sql(text):
    match = re.search(r"SELECT.*?;", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(0)
    return None


# ==============================
# INPUT & RUN
# ==============================
question = st.text_input("Ask about your database:")

if question:
    with st.spinner("Thinking..."):
        try:
            agent = get_agent_with_few_shots(question)
            response = agent.invoke({"input": question})
            answer = response.get("output", str(response))

            st.subheader("💡 Answer")
            st.write(answer)

            sql_query = extract_sql(answer)
            if sql_query:
                st.subheader("📊 Query Result")
                try:
                    result = db.run(sql_query)
                    st.write(result) if result else st.info("Query executed but returned no rows.")
                except Exception as e:
                    st.error(f"SQL Execution Error: {e}")

        except Exception as e:
            st.error(f"Error: {e}")
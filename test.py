import streamlit as st
import google.generativeai as genai
import pandas as pd
from sqlalchemy import create_engine, text
import re
from dotenv import load_dotenv
import os

# ---------- Configuration ----------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DB_URL = "postgresql://postgres:oDAgdjNFOwFBqaeyGdwftUSKrofzPjdV@tramway.proxy.rlwy.net:46516/railway"

genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel("models/gemini-2.5-flash")

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Postgres SQL Chatbot")
st.title("Chat with DB")

# ---------- Database Functions ----------
@st.cache(allow_output_mutation=True)
def get_engine():
    return create_engine(DB_URL)

@st.cache(allow_output_mutation=True)
def get_schema():
    engine = get_engine()
    inspector_query = text("""
        SELECT table_name, column_name
        FROM information_schema.columns 
        WHERE table_schema = 'public'
        ORDER BY table_name, ordinal_position;
    """)
    schema_dict = {}
    try:
        with engine.connect() as conn:
            result = conn.execute(inspector_query)
            for row in result:
                table_name, column_name = row[0], row[1]
                if table_name not in schema_dict:
                    schema_dict[table_name] = []
                schema_dict[table_name].append(column_name)
    except Exception as e:
        st.error(f"ERROR reading schema: {e}")
    return schema_dict

def quote_identifiers(sql, schema_dict):
    """
    Automatically adds double quotes around table and column names if needed,
    but avoids double quoting.
    """
    for table, columns in schema_dict.items():
        sql = re.sub(rf'(?<!")\b{table}\b(?!")', f'"{table}"', sql)
        for col in columns:
            sql = re.sub(rf'(?<!")\b{col}\b(?!")', f'"{col}"', sql)
    return sql

def get_sql_from_gemini(question, schema_dict):
    schema_str = ""
    for table, columns in schema_dict.items():
        schema_str += f"\nTable: {table}\nColumns: {', '.join(columns)}\n"
    
    prompt = f"""
You are an expert PostgreSQL Data Analyst.

Database schema:
{schema_str}

Write a PostgreSQL query to answer this question: {question}
Return ONLY the SQL query.
"""
    response = model.generate_content(prompt)
    sql = response.text.replace("```sql", "").replace("```", "").strip()
    sql = quote_identifiers(sql, schema_dict)
    return sql

def run_query(sql):
    engine = get_engine()
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            df = pd.DataFrame(result.fetchall(), columns=result.keys())
            if df.empty:
                return None  # No results
            return df
    except Exception as e:
        st.error(f"SQL Execution Error: {e}")
        return None

def get_chat_response(question, sql, data):
    if data is None or data.empty:
        return "No results found."
    prompt = f"""
User Question: {question}
Generated SQL Query: {sql}
Data retrieved from the query:
{data}

Answer the question in natural language.
"""
    response = model.generate_content(prompt)
    return response.text.strip()

# ---------- Streamlit Chat Interface ----------
question = st.text_input("Ask a question about your database:")

if st.button("Submit") and question:
    schema_dict = get_schema()
    
    # ---------- Generate SQL ----------
    with st.spinner("Generating SQL..."):
        sql = get_sql_from_gemini(question, schema_dict)
        st.subheader("Generated SQL Query")
        st.code(sql, language="sql")
    
    # ---------- Run SQL ----------
    with st.spinner("Running SQL query..."):
        data = run_query(sql)
        if data is not None:
            st.subheader("Query Results")
            st.dataframe(data)
        else:
            st.warning("No data returned or there was an error executing SQL.")
    
    # ---------- Generate Chat Response ----------
    with st.spinner("Generating answer..."):
        answer = get_chat_response(question, sql, data)
        st.subheader("Answer")
        st.success(answer)
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — RAG Assistant",
    page_icon="📖",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "doc_name" not in st.session_state:
    st.session_state.doc_name = None


# ─────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_embedding_model():
    return MistralAIEmbeddings(model="mistral-embed")


@st.cache_resource
def get_llm():
    return ChatMistralAI(model="mistral-small-latest")


# ─────────────────────────────────────────────────────────────
# Build Vector Store
# ─────────────────────────────────────────────────────────────
def build_vectorstore(pdf_bytes, filename):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    chunks = splitter.split_documents(docs)

    embedding_model = get_embedding_model()

    persist_dir = f"chroma_db_{filename.replace(' ', '_').replace('.pdf', '')}"

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir,
    )

    return vectorstore, len(chunks)


# ─────────────────────────────────────────────────────────────
# RAG Query
# ─────────────────────────────────────────────────────────────
def ask(query):
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr", search_kwargs={"k": 4}
    )

    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Use ONLY the context below to answer the question.

Context:
{context}

Question:
{question}
""")

    final_prompt = prompt.format(context=context, question=query)

    llm = get_llm()
    response = llm.invoke(final_prompt)

    return response.content


# ─────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────
st.title("📖 DocMind — RAG Assistant")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    if st.button("Process Document"):
        with st.spinner("Processing..."):
            vs, n_chunks = build_vectorstore(uploaded_file.read(), uploaded_file.name)

        st.session_state.vectorstore = vs
        st.session_state.doc_name = uploaded_file.name
        st.success(f"{n_chunks} chunks indexed!")


# ─────────────────────────────────────────────────────────────
# Chat Interface
# ─────────────────────────────────────────────────────────────
if st.session_state.vectorstore:
    query = st.chat_input("Ask a question about the document")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})

        with st.spinner("Thinking..."):
            answer = ask(query)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant").write(msg["content"])

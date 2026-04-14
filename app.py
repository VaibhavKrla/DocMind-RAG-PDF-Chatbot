import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — RAG Assistant",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap');

    /* Root variables */
    :root {
        --bg:        #0f0f11;
        --surface:   #17171b;
        --border:    #2a2a32;
        --accent:    #c9a84c;
        --accent-dim:#7a5e22;
        --text:      #e8e4dc;
        --muted:     #6b6870;
        --user-bg:   #1e1e24;
        --ai-bg:     #13131a;
    }

    /* Global reset */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }

    /* Hide Streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding: 2rem 2.5rem 4rem !important; max-width: 860px; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] * { color: var(--text) !important; }

    .sidebar-logo {
        font-family: 'Instrument Serif', serif;
        font-size: 1.9rem;
        letter-spacing: -0.02em;
        color: var(--accent) !important;
        margin-bottom: 0.15rem;
    }
    .sidebar-tagline {
        font-size: 0.78rem;
        color: var(--muted) !important;
        margin-bottom: 1.6rem;
    }
    .sidebar-section {
        font-size: 0.7rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--muted) !important;
        margin: 1.4rem 0 0.6rem;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        border: 1.5px dashed var(--border) !important;
        border-radius: 10px !important;
        background: var(--bg) !important;
        padding: 0.5rem !important;
        transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover { border-color: var(--accent-dim) !important; }

    /* ── Buttons ── */
    .stButton > button {
        background: var(--accent) !important;
        color: #0f0f11 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 0.55rem 1.2rem !important;
        width: 100% !important;
        transition: opacity 0.2s !important;
    }
    .stButton > button:hover { opacity: 0.85 !important; }
    .stButton > button:disabled { opacity: 0.35 !important; background: var(--muted) !important; }

    /* ── Page title ── */
    .page-title {
        font-family: 'Instrument Serif', serif;
        font-size: 2.4rem;
        letter-spacing: -0.03em;
        color: var(--text);
        margin-bottom: 0.2rem;
    }
    .page-subtitle {
        font-size: 0.9rem;
        color: var(--muted);
        margin-bottom: 2rem;
    }

    /* ── Status pill ── */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.78rem;
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-weight: 500;
        margin-bottom: 1.8rem;
    }
    .status-ready   { background: #1a2e1a; color: #5cba6e; border: 1px solid #2d5c35; }
    .status-pending { background: #2a2115; color: var(--accent); border: 1px solid var(--accent-dim); }
    .status-empty   { background: #1e1e24; color: var(--muted); border: 1px solid var(--border); }

    /* ── Chat messages ── */
    .chat-wrap { display: flex; flex-direction: column; gap: 1rem; margin-bottom: 1.5rem; }

    .msg {
        display: flex;
        gap: 0.8rem;
        align-items: flex-start;
        animation: fadeUp 0.25s ease;
    }
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(6px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .msg-avatar {
        flex-shrink: 0;
        width: 30px; height: 30px;
        border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .avatar-user { background: var(--accent-dim); color: var(--accent); }
    .avatar-ai   { background: #1e2635; color: #6499d4; }

    .msg-bubble {
        flex: 1;
        padding: 0.8rem 1rem;
        border-radius: 10px;
        font-size: 0.92rem;
        line-height: 1.65;
        border: 1px solid transparent;
    }
    .bubble-user { background: var(--user-bg); border-color: var(--border); }
    .bubble-ai   { background: var(--ai-bg);   border-color: var(--border); }

    /* ── Chat input ── */
    .stChatInput > div {
        border: 1.5px solid var(--border) !important;
        border-radius: 12px !important;
        background: var(--surface) !important;
        transition: border-color 0.2s !important;
    }
    .stChatInput > div:focus-within { border-color: var(--accent) !important; }
    .stChatInput textarea {
        color: var(--text) !important;
        background: transparent !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.92rem !important;
    }

    /* ── Divider ── */
    hr { border-color: var(--border) !important; margin: 1rem 0 !important; }

    /* ── Progress / spinner ── */
    .stSpinner > div { border-top-color: var(--accent) !important; }

    /* ── Misc ── */
    .empty-state {
        text-align: center;
        padding: 4rem 2rem;
        color: var(--muted);
    }
    .empty-state .icon { font-size: 2.5rem; margin-bottom: 0.8rem; }
    .empty-state p { font-size: 0.9rem; line-height: 1.6; }

    [data-testid="stProgress"] > div > div { background: var(--accent) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state init ─────────────────────────────────────────────────────────
for key, default in {
    "messages": [],
    "vectorstore": None,
    "doc_name": None,
    "processing": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return MistralAIEmbeddings(model="mistral-embed")


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatMistralAI(model="mistral-small-2506")


def build_vectorstore(pdf_bytes: bytes, filename: str):
    """Save PDF to a temp file, chunk it, embed it, store in Chroma."""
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

    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir,
    )
    return vs, len(chunks)


def ask(query: str) -> str:
    """Run RAG pipeline and return the AI answer."""
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document." """,
            ),
            (
                "human",
                """Context:
{context}

Question:
{question}""",
            ),
        ]
    )

    retrieved_docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    final_prompt = prompt.invoke({"context": context, "question": query})

    llm = get_llm()
    response = llm.invoke(final_prompt)
    return response.content


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">DocMind</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-tagline">Retrieval-Augmented Generation · Powered by Mistral</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-section">📄 Document</div>', unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        label="Upload a PDF",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        process_btn = st.button("⚡ Process Document", key="process")

        if process_btn:
            st.session_state.processing = True
            st.session_state.messages = []  # clear old chat
            with st.spinner("Chunking and embedding…"):
                vs, n_chunks = build_vectorstore(
                    uploaded_file.read(), uploaded_file.name
                )
            st.session_state.vectorstore = vs
            st.session_state.doc_name = uploaded_file.name
            st.session_state.processing = False
            st.success(f"✓ {n_chunks} chunks indexed")

    st.markdown('<div class="sidebar-section">⚙ Settings</div>', unsafe_allow_html=True)
    chunk_info = st.empty()

    if st.session_state.doc_name:
        st.markdown("---")
        st.markdown(
            f"<span style='font-size:0.78rem;color:#6b6870;'>Active doc:</span><br>"
            f"<span style='font-size:0.85rem;color:#c9a84c;font-weight:500;'>{st.session_state.doc_name}</span>",
            unsafe_allow_html=True,
        )
        if st.button("🗑 Clear & reset", key="clear"):
            st.session_state.messages = []
            st.session_state.vectorstore = None
            st.session_state.doc_name = None
            st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="page-title">Ask your document</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-subtitle">Upload a PDF, process it, then ask anything about its contents.</div>',
    unsafe_allow_html=True,
)

# Status pill
if st.session_state.vectorstore:
    st.markdown(
        f'<div class="status-pill status-ready">● Ready — {st.session_state.doc_name}</div>',
        unsafe_allow_html=True,
    )
elif uploaded_file and not st.session_state.vectorstore:
    st.markdown(
        '<div class="status-pill status-pending">◐ File uploaded — click Process to index</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="status-pill status-empty">○ No document loaded</div>',
        unsafe_allow_html=True,
    )

# Chat history
if st.session_state.messages:
    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div class="msg">
                    <div class="msg-avatar avatar-user">U</div>
                    <div class="msg-bubble bubble-user">{msg["content"]}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="msg">
                    <div class="msg-avatar avatar-ai">AI</div>
                    <div class="msg-bubble bubble-ai">{msg["content"]}</div>
                </div>""",
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)
else:
    if st.session_state.vectorstore:
        st.markdown(
            """
            <div class="empty-state">
                <div class="icon">💬</div>
                <p>Your document is indexed and ready.<br>Type a question below to get started.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div class="icon">📖</div>
                <p>Upload a PDF from the sidebar,<br>process it, then start chatting.</p>
            </div>""",
            unsafe_allow_html=True,
        )

# Chat input
if query := st.chat_input(
    placeholder="Ask something about the document…",
    disabled=st.session_state.vectorstore is None,
):
    st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner("Thinking…"):
        answer = ask(query)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()

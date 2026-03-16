import streamlit as st
import os
import tempfile
from pathlib import Path

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap');

:root {
    --bg: #0d0f14; --surface: #141720; --border: #1e2330;
    --accent: #00e5a0; --accent2: #4f8eff; --text: #c8d0e0;
    --text-dim: #5a6380; --user-bubble: #1a2040; --bot-bubble: #111520;
}

.stApp { background: var(--bg); color: var(--text); font-family: 'Syne', sans-serif; }
.main .block-container { padding: 1.5rem 2rem; max-width: 900px; }
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stFileUploader"] { background: var(--bg); border: 1.5px dashed var(--border); border-radius: 10px; padding: 0.5rem; }

.stButton > button {
    background: var(--accent) !important; color: #000 !important;
    font-family: 'JetBrains Mono', monospace !important; font-weight: 600 !important;
    border: none !important; border-radius: 8px !important; width: 100%; transition: all 0.2s !important;
}
.stButton > button:hover { background: #00ffc0 !important; transform: translateY(-1px); box-shadow: 0 4px 20px rgba(0,229,160,0.3) !important; }

.chat-container { display: flex; flex-direction: column; gap: 1rem; padding: 1rem 0; }
.message-row { display: flex; gap: 0.8rem; align-items: flex-start; animation: fadeUp 0.3s ease; }
.message-row.user { flex-direction: row-reverse; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }

.avatar { width: 36px; height: 36px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1rem; flex-shrink: 0; }
.avatar.bot  { background: linear-gradient(135deg, #00e5a0, #4f8eff); color: #000; }
.avatar.user { background: linear-gradient(135deg, #4f8eff, #a855f7); }

.bubble { max-width: 75%; padding: 0.8rem 1.1rem; border-radius: 14px; font-size: 0.92rem; line-height: 1.6; }
.bubble.bot  { background: var(--bot-bubble); border: 1px solid var(--border); border-top-left-radius: 4px; color: var(--text); }
.bubble.user { background: var(--user-bubble); border: 1px solid #2a3560; border-top-right-radius: 4px; color: #a8c0ff; }

.source-tag { display: inline-block; background: rgba(0,229,160,0.08); border: 1px solid rgba(0,229,160,0.2); color: var(--accent); font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; padding: 2px 8px; border-radius: 20px; margin: 4px 2px 0; }

.status-ready { background: rgba(0,229,160,0.1); border: 1px solid var(--accent); color: var(--accent); padding: 6px 12px; border-radius: 20px; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; text-align: center; margin: 0.5rem 0; }
.status-empty { background: rgba(90,99,128,0.1); border: 1px solid var(--text-dim); color: var(--text-dim); padding: 6px 12px; border-radius: 20px; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; text-align: center; margin: 0.5rem 0; }

.app-header { text-align: center; padding: 1rem 0 0.5rem; border-bottom: 1px solid var(--border); margin-bottom: 1.5rem; }
.app-header h1 { font-family: 'Syne', sans-serif; font-weight: 800; font-size: 2rem; background: linear-gradient(90deg, #00e5a0, #4f8eff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }
.app-header p { color: var(--text-dim); font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; margin: 0.2rem 0 0; }

.empty-state { text-align: center; padding: 4rem 2rem; color: var(--text-dim); }
.empty-state .icon { font-size: 3rem; margin-bottom: 1rem; }
.empty-state h3 { color: var(--text); font-size: 1.1rem; margin-bottom: 0.5rem; }
.empty-state p { font-size: 0.85rem; font-family: 'JetBrains Mono', monospace; }

hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────
for key, default in {
    "messages": [], "chain": None, "retriever": None,
    "chat_history": [], "doc_name": None, "chunk_count": 0
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────
# EMBEDDINGS (cached)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# ─────────────────────────────────────────
# BUILD RAG — fully modern, no deprecated imports
# ─────────────────────────────────────────
def build_rag(file_bytes, file_name, groq_api_key, chunk_size, chunk_overlap, top_k, model_name):
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    # Save uploaded file temporarily
    suffix = Path(file_name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    # Load document
    loader = PyPDFLoader(tmp_path) if suffix == ".pdf" else TextLoader(tmp_path, encoding="utf-8")
    docs = loader.load()
    os.unlink(tmp_path)

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)

    # Embed + FAISS
    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    # Groq LLM
    llm = ChatGroq(api_key=groq_api_key, model=model_name, temperature=0.2, max_tokens=1024)

    # Prompt with chat history
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Tum ek helpful assistant ho. Neeche diye context ke basis par jawab do.
Agar jawab context mein nahi hai toh kaho: 'Mujhe is baare mein document mein information nahi mili.'

Context:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    # LCEL chain
    chain = (
        RunnablePassthrough.assign(
            context=lambda x: "\n\n".join(d.page_content for d in retriever.invoke(x["question"]))
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever, len(chunks)


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🧠 RAG Chatbot")
    st.markdown("---")

    st.markdown("### 🔑 Groq API Key")
    groq_key = st.text_input("API Key", type="password", placeholder="gsk_...", label_visibility="collapsed")
    if not groq_key:
        st.markdown('<div class="status-empty">⚠ API key required</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🤖 Model")
    model_choice = st.selectbox(
        "Model", ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "qwen/qwen3-32b", "moonshotai/kimi-k2-instruct"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 📄 Document Upload")
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], label_visibility="collapsed")

    with st.expander("⚙️ Advanced Settings"):
        chunk_size    = st.slider("Chunk Size",    200, 1000, 500, 50)
        chunk_overlap = st.slider("Chunk Overlap",   0,  200,  50, 10)
        top_k         = st.slider("Top K Chunks",    1,    8,   3)

    if uploaded_file and groq_key:
        if st.button("🚀 Process Document"):
            with st.spinner("Processing... thoda wait karo ⏳"):
                try:
                    chain, retriever, n_chunks = build_rag(
                        uploaded_file.read(), uploaded_file.name,
                        groq_key, chunk_size, chunk_overlap, top_k, model_choice
                    )
                    st.session_state.chain        = chain
                    st.session_state.retriever    = retriever
                    st.session_state.chat_history = []
                    st.session_state.messages     = []
                    st.session_state.doc_name     = uploaded_file.name
                    st.session_state.chunk_count  = n_chunks
                    st.success(f"✅ Done! {n_chunks} chunks bane.")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    elif uploaded_file and not groq_key:
        st.warning("⚠️ Pehle API key daalo!")

    st.markdown("---")
    if st.session_state.chain:
        st.markdown(f'<div class="status-ready">✓ {st.session_state.doc_name}<br>{st.session_state.chunk_count} chunks indexed</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-empty">○ No document loaded</div>', unsafe_allow_html=True)

    if st.session_state.messages:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages     = []
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.7rem;color:#5a6380;text-align:center;">Free Stack:<br>HuggingFace Embeddings<br>FAISS Vector Store<br>Groq LLM API</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────
# MAIN CHAT AREA
# ─────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>RAG Chatbot 🧠</h1>
    <p>document upload karo → question poochho → answers pao</p>
</div>
""", unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown("""
    <div class="empty-state">
        <div class="icon">💬</div>
        <h3>Koi conversation nahi abhi tak</h3>
        <p>← Sidebar mein document upload karo aur shuru karo</p>
    </div>""", unsafe_allow_html=True)
else:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        role, content, sources = msg["role"], msg["content"], msg.get("sources", [])
        if role == "user":
            st.markdown(f'<div class="message-row user"><div class="avatar user">👤</div><div class="bubble user">{content}</div></div>', unsafe_allow_html=True)
        else:
            src_html = "".join(f'<span class="source-tag">📄 {s}</span>' for s in sources)
            st.markdown(f'<div class="message-row bot"><div class="avatar bot">🧠</div><div class="bubble bot">{content}<div style="margin-top:8px">{src_html}</div></div></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────
# CHAT INPUT
# ─────────────────────────────────────────
if prompt := st.chat_input("Document ke baare mein kuch poochho..."):
    if not st.session_state.chain:
        st.warning("⚠️ Pehle sidebar mein document upload karo aur 'Process Document' button dabaao!")
    else:
        from langchain_core.messages import HumanMessage, AIMessage

        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Soch raha hoon... 🤔"):
            try:
                answer = st.session_state.chain.invoke({
                    "question": prompt,
                    "chat_history": st.session_state.chat_history
                })

                source_docs = st.session_state.retriever.invoke(prompt)
                sources = [(d.page_content[:60].replace("\n", " ").strip() + "...") for d in source_docs[:2]]

                st.session_state.chat_history.append(HumanMessage(content=prompt))
                st.session_state.chat_history.append(AIMessage(content=answer))
                if len(st.session_state.chat_history) > 10:
                    st.session_state.chat_history = st.session_state.chat_history[-10:]

                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

            except Exception as e:
                st.session_state.messages.append({"role": "assistant", "content": f"❌ Error: {str(e)}", "sources": []})

        st.rerun()
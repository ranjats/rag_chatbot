# 🧠 RAG Chatbot — Free Stack

PDF/TXT documents pe conversational Q&A — bilkul free!

## Tech Stack (Sab Free!)
- **Embeddings**: HuggingFace `all-MiniLM-L6-v2` (local, free)
- **Vector Store**: FAISS (local, free)
- **LLM**: Groq API (free tier)
- **UI**: Streamlit

---

## Setup (5 minutes)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Free Groq API key lo
- Jaao: https://console.groq.com
- Sign up karo (free)
- API Keys section mein jaake key banao
- Copy karo `gsk_...` wali key

### 3. Run karo
```bash
streamlit run app.py
```

Browser mein `http://localhost:8501` khulega

---

## Kaise use karein

1. **Sidebar mein Groq API key daalo**
2. **PDF ya TXT file upload karo**
3. **"Process Document" button dabaao**
4. **Chat mein question poochho!**

---

## Available Models (Groq Free Tier)

| Model | Speed | Quality |
|-------|-------|---------|
| `llama3-8b-8192` | ⚡ Fastest | Good |
| `llama3-70b-8192` | Medium | Best |
| `mixtral-8x7b-32768` | Fast | Very Good |
| `gemma2-9b-it` | Fast | Good |

---

## Advanced Settings

- **Chunk Size**: Document kitne bade pieces mein tode (default: 500)
- **Chunk Overlap**: Adjacent chunks mein shared content (default: 50)
- **Top K**: Kitne chunks retrieve karein per query (default: 3)

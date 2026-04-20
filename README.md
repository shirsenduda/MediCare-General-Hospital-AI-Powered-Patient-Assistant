# 🏥 MediCare General Hospital — AI-Powered Patient Assistant

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/LangGraph-Agentic-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Groq-LLaMA_3.3_70B-orange?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Store-purple?style=for-the-badge"/>
</p>

<p align="center">
  A 24/7 intelligent hospital chatbot built with a <strong>RAG pipeline</strong> + <strong>LangGraph agentic architecture</strong>, deployed as a Streamlit web application.
</p>

---

## 📌 Problem Statement

Hospitals receive a large volume of daily patient enquiries regarding OPD timings, doctor availability, consultation fees, appointment procedures, insurance coverage, emergency contacts, and health packages. Handling these manually leads to long wait times, unanswered calls, and patient frustration — especially during off-hours.

This project delivers an intelligent, always-available AI assistant that accurately answers patient queries in real time, reduces staff burden, and ensures reliable information without delays.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 **RAG-Based Retrieval** | ChromaDB vector store with Sentence Transformer embeddings over 10 curated hospital knowledge documents |
| 🧭 **Intelligent Routing** | LangGraph router classifies each query and directs it to the correct pipeline: RAG, memory-only, or datetime tool |
| ✅ **Faithfulness Evaluation** | Every response is auto-scored (0.0–1.0) against retrieved context; responses below 0.7 are automatically regenerated |
| 🧠 **Conversation Memory** | Rolling 6-message history for natural follow-up questions; patient names remembered within a session |
| 🕐 **Datetime Tool** | Real-time date/day awareness — accurately answers queries like *"Is OPD open today?"* |
| 🚨 **Emergency Awareness** | Any emergency query immediately surfaces the 24/7 helpline: **040-99887766** |
| 💬 **Streamlit UI** | Clean chat interface with sidebar showing Session ID, covered topics, and helpline numbers |

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│           LangGraph State Machine        │
│                                         │
│   ┌──────────┐    ┌──────────────────┐  │
│   │  Router  │───▶│  RAG Retrieval   │  │
│   │  (LLM)   │    │  (ChromaDB)      │  │
│   └──────────┘    └──────────────────┘  │
│        │          ┌──────────────────┐  │
│        ├─────────▶│  Memory-Only     │  │
│        │          │  Response        │  │
│        │          └──────────────────┘  │
│        │          ┌──────────────────┐  │
│        └─────────▶│  Datetime Tool   │  │
│                   └──────────────────┘  │
│                          │              │
│                   ┌──────▼───────┐      │
│                   │ Faithfulness │      │
│                   │   Evaluator  │      │
│                   └──────────────┘      │
└─────────────────────────────────────────┘
    │
    ▼
 Response to User
```

---

## 🛠️ Tech Stack

| Category | Technology | Purpose |
|---|---|---|
| **LLM** | Groq API — LLaMA 3.3 70B | Core language model for generation & routing |
| **Agent Framework** | LangGraph (StateGraph) | Multi-node agentic workflow with conditional routing |
| **Vector Store** | ChromaDB | In-memory vector database for document retrieval |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Semantic similarity search |
| **LLM Interface** | LangChain (`langchain-groq`) | LLM abstraction and message formatting |
| **Frontend** | Streamlit | Web-based chat interface |
| **Memory** | LangGraph MemorySaver | Conversation checkpointing per session |
| **Environment** | python-dotenv | Secure API key management |
| **Language** | Python 3.x | Primary programming language |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- A [Groq API key](https://console.groq.com)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/shirsenduda/MediCare-General-Hospital-AI-Powered-Patient-Assistant.git
cd MediCare-General-Hospital-AI-Powered-Patient-Assistant

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> ⚠️ **Never commit your `.env` file.** It is listed in `.gitignore`.

### Run the App

```bash
streamlit run capstone_streamlit.py
```

The app will open at `http://localhost:8501`.

---

## 📂 Project Structure

```
├── capstone_streamlit.py   # Main Streamlit application
├── agent.py                # LangGraph agentic pipeline (router, RAG, evaluator)
├── .env                    # API keys (not committed)
├── .gitignore
└── requirements.txt
```

---

## 💡 Unique Highlights

- **Self-Correcting Quality Gate** — Automated faithfulness scoring with auto-regeneration below threshold, built directly into the agent pipeline.
- **Genuinely Agentic** — Three distinct execution paths selected dynamically by an LLM-powered router, not a simple prompt-response chain.
- **Domain-Specific Knowledge Base** — 10 structured documents covering every major patient query category, minimising hallucination.
- **Safety-First Design** — Emergency detection is hardcoded; any emergency query always receives the 24/7 helpline regardless of routing.
- **Personalised Experience** — Patient name detection and in-session memory for a warmer, human-like interaction.

---

## 🔮 Future Improvements

- [ ] Real-time Hospital Management System (HMS) integration for live bed availability and appointment slots
- [ ] Multilingual support (Hindi, Telugu, Bengali)
- [ ] Voice interface with speech-to-text and text-to-speech
- [ ] Actual appointment booking action tool
- [ ] Patient portal integration (records, reports, prescriptions)
- [ ] Persistent long-term memory across sessions

---

## 👤 Author

**Shirsendu Das**
B.Tech CSE, 3rd Year | Roll No: 24057071
Capstone Project — Agentic AI | April 2026

---

## 📄 License

This project is submitted as an academic capstone project. All rights reserved © 2026 Shirsendu Das.

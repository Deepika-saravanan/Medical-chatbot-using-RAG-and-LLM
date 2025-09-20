# MediRAG – AI‑Powered Medical Chatbot Using RAG & LLM

MediRAG is a medical question-answering chatbot that combines Retrieval-Augmented Generation (RAG) with Large Language Models (LLMs) to deliver accurate, context-aware medical responses.
It is designed for clinicians, medical students, or health-aware users who need reliable and explainable health guidance based on trusted PDF documents.
---

## 🔧 Features

- **PDF-based Knowledge Base**: Ingests medical documents (e.g. peer-reviewed papers, guidelines) as vector embeddings in Pinecone.
- **Retrieval Layer (RAG)**: Retrieves most relevant passages before answering to reduce hallucinations.
- **LLM Generation**: Uses an LLM (e.g. OpenAI GPT‑3.5 / open-source variant) to generate informed responses.
- **Iterative Follow‑Up Queries** (optional): Ask follow-up questions for deeper reasoning (inspired by i‑MedRAG architecture).  
- **Web UI (Flask)**: Interactive chat interface with real-time responses.
- **Returns Chat History & Feedback**: Optional logging of conversation metadata and user feedback.

---

## 🚀 Installation & Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/Deepika-saravanan/Medical-chatbot-using-RAG-and-LLM.git
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # (macOS/Linux)
   venv\Scripts\activate     # (Windows PowerShell)
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add document PDFs**
   Place medical reference PDFs (e.g. PubMed guidelines) into `data/`.

5. **Ingest documents and build index**

   ```bash
   python store_index.py
   ```

6. **Run the web app (Flask)**

   ```bash
   python app.py
   ```

   Access at `http://127.0.0.1:8000` 

---

## 🧠 How It Works

1. **Vectorization**: `helper.py` loads PDFs, splits text into chunks, computes embeddings (all-MiniLM-L6-v2), and stores them in Chroma DB.
2. **Retrieval**: When a user submits a query, the retriever fetches the most relevant text chunks from the vector store.
3. **LLM Prompting**: Retrieved context is injected into a prompt template (prompt.py) for the LLM.
4. **Response Generation**: The LLM (Flan-T5-Large) generates an answer grounded in retrieved medical evidence.
5. **Contextual Dialogue**: Conversation history is maintained, and follow-up questions are reformulated for clarity.

---

## 🧪 Example Use

```text
User: "What’s the recommended dosage of ibuprofen for a 12‑year‑old child with fever?"

Bot: "Based on pediatric dosage guidelines from trusted sources: 
– Ibuprofen 10 mg/kg every 6–8 hours, max 40 mg/kg per day. 
– For a 35 kg child, typically 350 mg every 6–8 hours. 
Please consult a pediatrician before administering."

Assistant may follow up: “Does the child have any known allergies to NSAIDs?”
```

---

## ⚙️ Customization & Configuration

   * Modify LLM model in app.py (repo_id="google/flan-t5-large" → another HuggingFace model).
   * Change embedding model in helper.py (all-MiniLM-L6-v2 → another sentence transformer).
   * Update prompt templates in prompt.py for domain-specific responses.
   * Switch vector store (Chroma → FAISS, Qdrant, etc.) in store_index.py.
---


## ⚠️ Disclaimer

**Not for clinical use.** Always validate chatbot answers with certified medical professionals. This project is intended for educational and informational purposes only.

---

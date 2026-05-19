# 📄 RAG PDF Chatbot

A Retrieval-Augmented Generation (RAG) based PDF Chatbot built using **Python, Streamlit, LangChain, FAISS, and Large Language Models (LLMs)**.

This application allows users to upload PDF documents and interact with them using natural language queries. The chatbot retrieves relevant document chunks using semantic similarity search and generates context-aware responses using an LLM.

---

## Features

- Upload and process PDF documents
- Extract and preprocess PDF text
- Semantic search using vector embeddings
- Context-aware question answering
- Interactive chatbot interface
- FAISS vector database integration
- LangChain-based RAG pipeline
- Support for OpenAI/Ollama LLMs
- Streamlit web interface

---

## Tech Stack:-

### Languages
- Python

### Frameworks & Libraries
- Streamlit
- LangChain
- FAISS
- HuggingFace Embeddings
- PyPDF2 / pdfplumber
- OpenAI API / Ollama

### AI/ML Concepts
- Retrieval-Augmented Generation (RAG)
- Vector Embeddings
- Semantic Similarity Search
- Large Language Models (LLMs)

---

# How the System Works

```text
PDF Upload
     ↓
Text Extraction
     ↓
Text Chunking
     ↓
Embedding Generation
     ↓
FAISS Vector Store
     ↓
User Query
     ↓
Similarity Search
     ↓
Relevant Context Retrieval
     ↓
LLM Response Generation
     ↓
Answer Display
```

---

# Installation & Setup

## Clone the Repository

```bash
git clone https://github.com/your-username/rag-pdf-chatbot.git
cd rag-pdf-chatbot
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Environment Variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_api_key
```

If using Ollama locally:

- Install Ollama
- Pull required models
- Ensure Ollama server is running

Example:

```bash
ollama run llama3
```

---

# Run the Application

```bash
streamlit run app.py
```

---

# Example Queries

- Summarize this document
- What are the key findings?
- Explain the methodology section
- Give me a short overview
- What technologies are mentioned?
- Extract important points from the PDF

---

# Project Structure

```text
rag-pdf-chatbot/
│
├── app.py
├── requirements.txt
├── README.md
│
├── utils/
│   ├── pdf_processing.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   └── llm_handler.py
│
├── data/
├── vectorstore/
├── templates/
└── assets/
```

---


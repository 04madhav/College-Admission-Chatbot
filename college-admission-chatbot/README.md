# 🎓 Domain-Specific LLM Chatbot (Offline & Free)

A domain-specific chatbot built using **Retrieval Augmented Generation (RAG)** with a **locally hosted LLaMA 3 model**.  
The chatbot answers questions strictly from provided documents (college admission data).

## 🚀 Features
- Fully offline (no API keys, no billing)
- Uses local LLaMA 3 via Ollama
- FAISS vector search
- Domain-restricted answers (no hallucination)
- Resume & interview ready

## 🛠 Tech Stack
- Python
- LangChain (community modules)
- FAISS
- Ollama
- LLaMA 3

## 📁 Project Structure

college-admission-chatbot/
├── data/
├── src/
├── requirements.txt
├── README.md
└── .gitignore


## ⚙️ Setup Instructions

### 1 Install Ollama
Download from: https://ollama.com/download

```bash
ollama pull llama3

### 2 Install Python dependencies

pip install -r requirements.txt

### 3 Index documents

python src/ingest.py

### 4 Run chatbot

python src/chatbot.py


⭐ If you like this project, give it a star!

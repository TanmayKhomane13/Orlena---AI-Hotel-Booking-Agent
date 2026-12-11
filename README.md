<div align="center">

# ORLENA — AI Hotel Discovery & Booking Assistant

*Discover hotels. Explore possibilities. Simply converse.*

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/ChromaDB-FF6F61?style=for-the-badge" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
</p>

</div>

## Overview

**ORLENA** is an AI-powered hotel discovery and booking assistant designed to make hotel exploration intuitive through natural-language conversation. Instead of navigating multiple filters and static pages, users can converse with ORLENA to discover properties, explore policies and amenities, and run structured queries.

The system combines a fine-tuned intent classification model, Retrieval-Augmented Generation (RAG), and tool calling to route each user query to the appropriate pipeline. The current milestone focuses on a local MVP, with live room availability, dynamic pricing, and booking workflows planned for future iterations.

---

## Key Features

- **Intent Classification:** Routes incoming queries using a fine-tuned `DistilBERT` model with LoRA adapters.
- **Retrieval-Augmented Generation (RAG):** Retrieves static hotel knowledge from PDF documents indexed in `ChromaDB` to answer descriptive and policy questions.
- **Structured Hotel Discovery:** Queries `SQLite` via tool calling to filter hotels by name, location, and star rating.
- **Local LLM Reasoning & Tool Calling:** Uses `Qwen2.5-3B-Instruct` for tool selection, argument extraction, and natural-language response generation.
- **Stage-by-Stage Activity Tracking:** Surfaces intermediate processing stages in the Gradio UI while handling a query.

---

## System Architecture

ORLENA separates query understanding, unstructured knowledge retrieval, and structured database operations into a modular pipeline:

```text
User Query (Gradio UI)
   │
   ▼
Intent Classifier (DistilBERT + LoRA)
   │
   ├──► GENERAL       ──► Direct conversational response (Qwen2.5-3B-Instruct)
   ├──► RAG_QUERY     ──► Semantic search in ChromaDB ──► Grounded LLM response
   ├──► TOOL_CALLING  ──► Argument extraction ──► SQLite tool execution ──► LLM response
   └──► OUT_OF_SCOPE  ──► Polite redirection response
```

### Intent Categories

| Intent | Purpose |
| :--- | :--- |
| `GENERAL` | Greetings and general questions about ORLENA |
| `RAG_QUERY` | Static hotel profiles, policies, room categories, amenities, and services |
| `TOOL_CALLING` | Hotel discovery and structured database operations |
| `OUT_OF_SCOPE` | Queries unrelated to hotel discovery or assistance |

### Dual-Store Information Retrieval

- **ChromaDB (Unstructured Knowledge):** Stores embeddings of hotel PDF knowledge-base documents (`data/Hotel_PDFs/`) for semantic retrieval of descriptive property details.
- **SQLite (Structured Data):** Stores relational hotel and room-type records (`schema.sql`, `seed_db.py`) to support structured filtering, inventory, and future pricing/booking operations.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & UI** | Python 3.11, Gradio |
| **ML & Fine-Tuning** | PyTorch, Hugging Face Transformers, PEFT (LoRA) |
| **RAG & Embeddings** | LangChain, ChromaDB, Sentence Transformers |
| **Database** | SQLite |
| **Models** | DistilBERT (Intent Router), Qwen2.5-3B-Instruct (LLM) |

<p>
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Transformers" />
  <img src="https://img.shields.io/badge/PEFT%20%7C%20LoRA-7952B3?style=for-the-badge" alt="PEFT LoRA" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Sentence Transformers" />
  <img src="https://img.shields.io/badge/Qwen2.5--3B-6366F1?style=for-the-badge" alt="Qwen2.5-3B-Instruct" />
</p>

---

## Project Structure

```text
ORLENA/
├── data/
│   └── Hotel_PDFs/                  # Static hotel knowledge-base PDFs
├── models/
│   └── Orlena_Intent_Router_Lora/   # Fine-tuned LoRA intent classifier adapter
├── notebooks/
│   └── hotel_document_ingestion.ipynb
├── Orlena_KB/                       # Persisted ChromaDB vector store
├── app.py                           # Gradio chat interface
├── orlena.py                        # Core AI pipeline, routing, and tools
├── prompts.py                       # LLM system and tool prompt templates
├── database.py                      # SQLite connection and schema initialization
├── schema.sql                       # Relational database schema
├── seed_db.py                       # Demo hotel and room-type seeding script
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11
- Git
- Sufficient RAM/VRAM for local `Qwen2.5-3B-Instruct` and `DistilBERT` inference
- Local model weights and LoRA adapter files

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd ORLENA
```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv orlena_env
```

- **macOS / Linux:** `source orlena_env/bin/activate`
- **Windows:** `orlena_env\Scripts\activate`

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Local Models

Verify that the model and LoRA adapter paths in `orlena.py` match your local directories under `models/`.

### 5. Initialize & Seed the SQLite Database

```bash
python database.py
python seed_db.py
```

### 6. Build the ChromaDB Knowledge Base

Run `notebooks/hotel_document_ingestion.ipynb` to chunk the PDFs in `data/Hotel_PDFs/`, generate embeddings, and persist the collection in `Orlena_KB/`.

### 7. Launch the Application

```bash
python app.py
```

Open the local Gradio URL printed in your terminal to start chatting with ORLENA.

---

## Project Status

ORLENA is under active development. The current MVP implements intent-based routing, RAG-backed hotel Q&A, and SQLite-backed hotel discovery, with real-time availability, pricing, and end-to-end booking workflows planned for upcoming iterations.

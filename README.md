<div align="center">

<p align="center">
  <img src="images/Logo_banner.png" width="100%" /><br>
</p>

[Overview](#overview) • [Features](#key-features) • [Architecture](#system-architecture) • [Tech Stack](#tech-stack) • [Getting Started](#getting-started)

</div>

## Overview

**ORLENA** replaces rigid search filters and static booking pages with natural-language conversation. Users can ask open-ended questions about hotel policies and amenities, or run structured queries to filter properties by name, location, and star rating—all through a unified chat interface.

Under the hood, ORLENA routes each query through a fine-tuned intent classifier before dispatching it to either a **ChromaDB** vector store for unstructured PDF knowledge or a **SQLite** database via LLM tool calling. The current release is a **local MVP**, with live availability, dynamic pricing, and end-to-end booking planned next.

## Key Features

- **LoRA Intent Routing:** Classifies incoming queries in real time using a fine-tuned `DistilBERT` model with PEFT LoRA adapters.
- **Grounded RAG Pipeline:** Retrieves property profiles, policies, and room descriptions from PDF knowledge bases indexed in `ChromaDB`.
- **Structured SQLite Discovery:** Extracts query arguments and executes `SQLite` lookups to filter hotels by name, city/location, and star rating.
- **Local LLM Reasoning:** Runs `Qwen2.5-3B-Instruct` locally for tool selection, argument extraction, and natural-language response generation.
- **Live Stage Tracking:** Displays intermediate pipeline stages inside the `Gradio` UI as each query is processed.

## Screenshots

### 1. Hotel Information (RAG)
<p align="center">
  <img src="screenshots/hotel-rag-1.png" width="70%" /><br>
  <img src="screenshots/hotel-rag-2.png" width="70%" /><br>
</p>

### 2. Search Hotels
<p align="center">
  <img src="screenshots/search-hotels-1.png" width="70%" /><br>
  <img src="screenshots/search-hotels-2.png" width="70%" /><br>
</p>

### 3. Check Availability
<p align="center">
  <img src="screenshots/check-availability-1.png" width="70%" /><br>
  <img src="screenshots/check-availability-2.png" width="70%" />
</p>

### 4. Get Room Price
<p align="center">
  <img src="screenshots/get-room-price-1.png" width="70%" /><br>
  <img src="screenshots/get-room-price-2.png" width="70%" /><br>
</p>

## System Architecture

ORLENA decouples query routing, unstructured document retrieval, and relational database queries into a modular local pipeline:

```mermaid
flowchart TD
    User["User Query (Gradio UI)"] --> Router["Intent Classifier (DistilBERT + LoRA)"]

    Router -->|GENERAL| General["Direct Reply (Qwen2.5-3B-Instruct)"]
    Router -->|RAG_QUERY| Chroma["Semantic Search (ChromaDB)"]
    Router -->|TOOL_CALLING| ArgExtract["Argument Extraction (Qwen2.5-3B-Instruct)"]
    Router -->|OUT_OF_SCOPE| Redirect["Polite Redirection"]

    Chroma --> RagLLM["Grounded Response (Qwen2.5-3B-Instruct)"]
    ArgExtract --> SQLite["Structured Query (SQLite)"]
    SQLite --> ToolLLM["Tool Response (Qwen2.5-3B-Instruct)"]

    General --> UI["Gradio Chat Response & Stage Tracker"]
    RagLLM --> UI
    ToolLLM --> UI
    Redirect --> UI

    subgraph Stores ["Dual-Store Knowledge & Data Layer"]
        PDFs["Hotel PDFs (data/Hotel_PDFs/)"] -->|Ingestion & Embeddings| Chroma
        Schema["Schema & Seed (schema.sql, seed_db.py)"] -->|Relational Records| SQLite
    end
```

## Evaluation Benchmarks

To establish a quantitative baseline before LoRA fine-tuning `Qwen2.5-3B-Instruct`, ORLENA's ReAct tool-calling agent was evaluated across **15 single and multi-step hotel discovery and room availability queries**:

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&duration=2800&pause=1000&color=818CF8&center=true&vCenter=true&width=760&height=45&lines=Task+Success+Rate%3A+86.67%25+(13%2F15+Passed+%E2%86%92+Target+100%25);Tool+Calls+Executed%3A+34+%2F+30+Expected+(+4+Overrun);Redundant+Tool+Calls%3A+5+Redundant+%E2%86%92+Target+0;ReAct+Iterations%3A+49+%2F+45+Expected+(1%3A1+Target)" alt="ORLENA Animated Benchmark Ticker" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Task_Success-86.67%25_(13%2F15)-10B981?style=for-the-badge&logo=target&logoColor=white" alt="Task Success" />
  <img src="https://img.shields.io/badge/Tool_Calls-34_Actual_%2F_30_Exp-6366F1?style=for-the-badge&logo=databricks&logoColor=white" alt="Tool Calls" />
  <img src="https://img.shields.io/badge/Redundant_Calls-5_(Target:_0)-F43F5E?style=for-the-badge&logo=alertmanager&logoColor=white" alt="Redundant Calls" />
  <img src="https://img.shields.io/badge/ReAct_Iterations-49_Actual_%2F_45_Exp-F59E0B?style=for-the-badge&logo=loop&logoColor=white" alt="ReAct Iterations" />
</p>

| Metric | Expected | Baseline (Pre-LoRA) | Post-LoRA Target |
| :--- | :---: | :---: | :---: |
| **Task Success Rate** | 100% (15/15) | **86.67%** (13/15) | **≥ 95–100%** (14–15/15) |
| **Total Tool Calls** | 30 | **34** (+4 overrun) | **30** (0 variance) |
| **Redundant Tool Calls** | 0 | **5** (across 4 queries) | **0** |
| **Total ReAct Iterations** | 45 | **49** (+4 overrun) | **45** (1:1 step alignment) |

### Intent Categories

| Intent | Description |
| :--- | :--- |
| `GENERAL` | Greetings, small talk, and general questions about ORLENA |
| `RAG_QUERY` | Hotel profiles, policies, room categories, amenities, and services |
| `TOOL_CALLING` | Structured hotel discovery and database filtering |
| `OUT_OF_SCOPE` | Queries unrelated to hotel discovery or travel assistance |

### Dual-Store Retrieval

- **ChromaDB (`Orlena_KB/`):** Stores vector embeddings chunked from hotel PDFs in `data/Hotel_PDFs/` for semantic search over unstructured descriptions.
- **SQLite (`schema.sql`, `seed_db.py`):** Stores relational hotel and room-type records for deterministic filtering and future booking/inventory workflows.

## Tech Stack

<div align="center">

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Transformers" />
  <img src="https://img.shields.io/badge/PEFT%20%7C%20LoRA-7952B3?style=for-the-badge" alt="PEFT LoRA" />
</p>

<p>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/ChromaDB-FF6F61?style=for-the-badge" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Sentence Transformers" />
  <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Qwen2.5--3B-6366F1?style=for-the-badge" alt="Qwen2.5-3B-Instruct" />
</p>

</div>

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

## Getting Started

### Prerequisites

- **Python 3.11** and **Git**
- Sufficient RAM/VRAM for local `Qwen2.5-3B-Instruct` and `DistilBERT` inference
- Local model weights and LoRA adapter files placed under `models/`

### Installation & Setup

1. **Clone the repository**

   ```bash
   git clone <YOUR_REPOSITORY_URL>
   cd ORLENA
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv orlena_env
   ```

   - **macOS / Linux:** `source orlena_env/bin/activate`
   - **Windows:** `orlena_env\Scripts\activate`

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Verify local model paths**

   Ensure the base model and LoRA adapter paths in `orlena.py` point to your local directories inside `models/`.

5. **Initialize and seed the SQLite database**

   ```bash
   python database.py
   python seed_db.py
   ```

6. **Build the ChromaDB knowledge base**

   Run `notebooks/hotel_document_ingestion.ipynb` to chunk the PDFs in `data/Hotel_PDFs/`, generate embeddings, and persist the vector store in `Orlena_KB/`.

7. **Launch ORLENA**

   ```bash
   python app.py
   ```

   Open the local Gradio URL printed in your terminal to start chatting.

---

## Project Status

ORLENA is under active development. The current MVP implements intent-based routing, RAG-backed hotel Q&A, and SQLite-backed hotel discovery, with real-time availability, pricing, and end-to-end booking workflows planned for upcoming iterations.

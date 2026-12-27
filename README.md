<div align="center">

<p align="center">
  <img src="images/Logo_banner.png" width="100%" /><br>
</p>

[Overview](#overview) • [Features](#key-features) • [Architecture](#system-architecture) • [Tech Stack](#tech-stack) • [Getting Started](#getting-started)

</div>

## Overview

<span style = "color: #ff6300; font-family: Tenor Sans"> **ORLENA** </span> replaces rigid search filters and static booking pages with natural-language conversation. Users can ask open-ended questions about hotel policies and amenities, or run structured queries to filter properties by name, location, and star rating—all through a unified chat interface.

Under the hood, ORLENA routes each query through a fine-tuned intent classifier before dispatching it to either a **ChromaDB** vector store for unstructured PDF knowledge or a **SQLite** database via LLM tool calling. The current release is a **local MVP**, with live availability, dynamic pricing, and end-to-end booking planned next.

## Key Features

- **LoRA Intent Routing:** Classifies incoming queries in real time using a fine-tuned `DistilBERT` model with PEFT LoRA adapters.
- **Grounded RAG Pipeline:** Retrieves property profiles, policies, and room descriptions from PDF knowledge bases indexed in `ChromaDB`.
- **Structured SQLite Discovery:** Extracts query arguments and runs SQLite lookups over seeded hotel and room-type data to filter hotels by name, city, and star rating, and to check room availability and pricing for given dates.
- **Human-in-the-Loop Booking:** Requires explicit user confirmation before finalizing a booking, with transactional SQLite updates to create the reservation and adjust room inventory only after approval.
- **Local LLM Reasoning:** Runs `Qwen2.5-3B-Instruct` locally for tool selection, argument extraction, and natural-language response generation.
- **Live Stage Tracking:** Displays intermediate pipeline stages inside the `Gradio` UI as each query is processed.

## Screenshots

### 1. Hotel Information (RAG)
<p align="center">
  <img src="screenshots/hotel-rag-1.png" width="70%" /><br>
  <img src="screenshots/hotel-rag-2.png" width="70%" /><br>
</p>

### 2. Multi-Tool Execution

#### a. Hotel Discovery & Room Availability
**Test Query:**

> Find 5-star hotels in Mumbai and check availability of a Luxury room at The Taj Mahal Palace from 15-12-2026 to 17-12-2026.

<p align="center">
  <img src="screenshots/multi-tool-execution-1.png" width="100%" />
</p>

#### b. Multiple Room Availability Checks
**Test Query:**

> Find 5-star hotels in Mumbai, check availability of 2 Superior rooms at The Taj Mahal Palace from 15-12-2026 to 17-12-2026, and then check availability of 1 Luxury room for the same dates.

<p align="center">
  <img src="screenshots/multi-tool-execution-2.png" width="100%" />
</p>

### 3. Human-in-the-Loop Booking
**Test Query:**

> Book 1 Deluxe room at Marquito's Guest House from December 15 to December 16, 2026.

<p align="center">
  <img src="screenshots/hitl_1.png" width="100%" />
</p>

<p align="center">
  <img src="screenshots/hitl_2.png" width="100%" />
</p>

<p align="center">
  <img src="screenshots/hitl_3.png" width="100%" />
</p>


## System Architecture

ORLENA decouples query routing, unstructured document retrieval, and relational database queries into a modular local pipeline:

```mermaid
flowchart TD
    User["User Query (Gradio UI)"] --> Router["Intent Classifier (DistilBERT + LoRA)"]

    Router -->|GENERAL| General["Direct Response (Orlena GenLLM)"]
    Router -->|RAG_QUERY| Decompose["Query Decomposition (Orlena GenLLM)"]
    Router -->|TOOL_CALLING| Agent["Custom ReAct Agent (Python Orchestration)"]
    Router -->|OUT_OF_SCOPE| Redirect["Polite Redirection"]

    Decompose -->|Independent Sub-Queries| Retriever["Semantic Retrieval (ChromaDB)"]
    Retriever -->|Retrieved & Deduplicated Chunks| RagLLM["Grounded Response (Orlena GenLLM)"]

    Agent --> Decision["LLM Decision (Orlena GenLLM)"]
    Decision --> Action{"Next Action"}

    Action -->|Tool Call| Tools["LangChain Tools"]
    Action -->|Finish| Final["Final Response"]
    Action -->|Clarification| Clarify["Request Missing Information"]

    Tools --> SQLite["SQLite Database"]
    SQLite --> Observation["Tool Observation"]
    Observation --> Agent

    Tools -->|Booking Request| Confirmation["Human Confirmation Gate"]
    Confirmation -->|Approved| Booking["book_room"]
    Confirmation -->|Rejected| Final
    Booking --> Final

    General --> UI["Gradio Chat Response & Stage Tracker"]
    RagLLM --> UI
    Final --> UI
    Clarify --> UI
    Redirect --> UI

    subgraph Stores ["Dual-Store Knowledge & Data Layer"]
        PDFs["Hotel PDFs"] -->|Ingestion & Embeddings| Chroma["ChromaDB"]
        Schema["Schema & Seed Data"] -->|Relational Records| SQLite
    end

    %% Branding Styling
    classDef dark fill:#151515,stroke:#ff6300,stroke-width:2px,color:#ffffff;
    classDef accent fill:#ff6300,stroke:#151515,stroke-width:2px,color:#000000;

    class User,Router,Decompose,Retriever,Agent,Decision,Action,Tools,Confirmation,SQLite,Chroma,PDFs,Schema dark;
    class General,RagLLM,Final,Clarify,Redirect,Booking,Observation,UI accent;

    style Stores fill:#151515,stroke:#ff6300,stroke-width:2px,color:#ffffff
    linkStyle default stroke:#ff6300,stroke-width:2px
```

## Evaluation Benchmarks

To establish a quantitative baseline before LoRA fine-tuning `Qwen2.5-3B-Instruct`, ORLENA's ReAct tool-calling agent was evaluated across **15 single and multi-step hotel discovery and room availability queries**:

### <b>Post-Fine-Tuning</b>

<p align="center">
  <img src="images/post-fine-tuning_metrics.svg" width="100%" alt="ORLENA Post-LoRA Benchmark Stats" />
</p>

<br />

---

<br />

### <b>Pre-Fine-Tuning</b>

<p align="center">
  <img src="images/pre-fine-tuning_metrics.svg" width="100%" alt="ORLENA Pre-LoRA Benchmark Stats" />
</p>

## Latency Benchmarks

### <b>End-to-End Agent Execution Latency</b>

<p align="center">
  <img src="images/agent_execution_latency.svg" width="100%" alt="ORLENA End-to-End Agent Execution Latency" />
</p>

### <b>RAG Pipeline Latency (5-Run Average)</b>

<p align="center">
  <img src="images/rag_latency_meter.svg" width="90%" alt="ORLENA RAG Latency Baseline" />
</p>

<br />

---

### <b>SQLite Tool Retrieval Latency</b>

<p align="center">
  <img src="images/sql_latency_meter.svg" width="90%" alt="ORLENA SQL Retrieval Latency Baseline" />
</p>

### Intent Categories

| Intent | Description |
| :--- | :--- |
| `GENERAL` | Greetings, small talk, and general questions about ORLENA |
| `RAG_QUERY` | Hotel profiles, policies, room categories, amenities, and services |
| `TOOL_CALLING` | Structured hotel discovery and database filtering |
| `OUT_OF_SCOPE` | Queries unrelated to hotel discovery or travel assistance |

### Dual-Store Retrieval

- **ChromaDB (`Orlena_KB/`):** Stores vector embeddings chunked from hotel PDFs in `data/Hotel_PDFs/` for semantic search over unstructured descriptions.
- **SQLite (`schema.sql`, `seed_db.py`):** Stores seeded hotel, room-type, inventory, and pricing records for deterministic filtering, availability checks, and confirmed bookings.

## RAG Architecture & Optimization

> [!TIP]
> **Query Decomposition**
>
> ORLENA uses LLM-based query decomposition to break complex user queries into smaller, independent sub-queries. Each sub-query is processed through ChromaDB retrieval, and the results are merged and deduplicated before being passed to the LLM for answer generation.

**Example:**

Original query:

> For The Taj Mahal Palace, Mumbai, what are the standard check-in and check-out timings, and what is the cancellation policy?

Decomposed queries:
- What are the check-in and check-out times at The Taj Mahal Palace?
- What cancellation policy does The Taj Mahal Palace have?

**Current Status:** Implemented and tested with compound hotel queries across multiple hotels.

## Tech Stack

<div align="center">

<table align="center">
  <tr>
    <td align="center" width="105">
      <a href="https://www.python.org/">
        <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="38" height="38" alt="Python" />
      </a>
      <br /><sub>Python</sub>
    </td>
    <td align="center" width="105">
      <a href="https://pytorch.org/">
        <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pytorch/pytorch-original.svg" width="38" height="38" alt="PyTorch" />
      </a>
      <br /><sub>PyTorch</sub>
    </td>
    <td align="center" width="105">
      <a href="https://huggingface.co/">
        <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="38" height="38" alt="Hugging Face" />
      </a>
      <br /><sub>Hugging Face</sub>
    </td>
    <td align="center" width="105">
      <a href="https://www.langchain.com/">
        <img src="https://cdn.simpleicons.org/langchain/2FA48A" width="38" height="38" alt="LangChain" />
      </a>
      <br /><sub>LangChain</sub>
    </td>
    <td align="center" width="105">
      <a href="https://www.trychroma.com/">
        <img src="https://avatars.githubusercontent.com/u/105881770?s=200&v=4" width="38" height="38" alt="ChromaDB" />
      </a>
      <br /><sub>ChromaDB</sub>
    </td>
    <td align="center" width="105">
      <a href="https://www.gradio.app/">
        <img src="https://cdn.simpleicons.org/gradio/F97316" width="38" height="38" alt="Gradio" />
      </a>
      <br /><sub>Gradio</sub>
    </td>
    <td align="center" width="105">
      <a href="https://www.sqlite.org/">
        <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/sqlite/sqlite-original.svg" width="38" height="38" alt="SQLite" />
      </a>
      <br /><sub>SQLite</sub>
    </td>
  </tr>
</table>

</div>

## Project Structure

```text
Orlena---AI-Hotel-Booking-Agent/
├── data/                                 # Static hotel knowledge-base PDFs and model-training datasets
├── images/                               # Benchmark & latency SVG cards
├── models/
│   ├── Orlena_GenLLM_v2/                 # Fine-tuned generative LLM
│   └── Orlena_Intent_Router_Lora/        # Fine-tuned LoRA intent classifier adapter
├── notebooks/
│   ├── 1. Orlena_Intent_Router.ipynb     # Intent router fine-tuning notebook
│   ├── 2. Document_Ingestion.ipynb       # PDF chunking & ChromaDB ingestion
│   └── 3. Orlena_GenLLM.ipynb            # Generative LLM fine-tuning notebook
├── Orlena_KB/                            # Persisted ChromaDB vector store
├── screenshots/                          # Application UI previews
├── app.py                                # Gradio chat interface
├── database.py                           # SQLite connection and schema initialization
├── orlena.py                             # Core AI pipeline and agent routing
├── prompts.py                            # LLM system and tool prompt templates
├── rag_helpers.py                        # Helper functions for RAG
├── schema.sql                            # Relational database schema
├── seed_db.py                            # Demo hotel and room-type seeding script
├── tools.py                              # Structured SQLite & RAG tool definitions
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

4. **Models**
    The models required to run ORLENA are hosted on Hugging Face.

    **[Download Models from Hugging Face](https://huggingface.co/TanmayKhomane13/Orlena/tree/main)**

    Download the model files and place them inside the `models/` directory in the project root.

    Ensure the directory structure matches the following:

    ```text
    models/
    ├── Orlena_Intent_Router_Lora/
    └── Orlena_GenLLM_v2/
    ```

5. **Verify local model paths**

   Ensure the base model and LoRA adapter paths in `orlena.py` point to your local directories inside `models/`.

6. **Initialize and seed the SQLite database**

   ```bash
   python database.py
   python seed_db.py
   ```

7. **Build the ChromaDB knowledge base**

   Run `notebooks/hotel_document_ingestion.ipynb` to chunk the PDFs in `data/Hotel_PDFs/`, generate embeddings, and persist the vector store in `Orlena_KB/`.

8. **Launch ORLENA**

   ```bash
   python app.py
   ```

   Open the local Gradio URL printed in your terminal to start chatting.

---

## Current Scope & Known Limitations

### 1. Conversation History and Session Management
- RAG conversation history is maintained using an in-memory Python list.
- The current implementation is designed for local, single-user usage.
- Conversation history is shared across active sessions because it is not isolated per user or Gradio session.
- History is not persisted and is cleared when the application restarts.

### 2. Mixed-Intent Queries
- ORLENA currently classifies each user query into a single intent: `GENERAL`, `RAG_QUERY`, `TOOL_CALLING`, or `OUT_OF_SCOPE`.
- Each query is routed to its corresponding workflow independently.
- Queries requiring multiple workflows in a single request are not currently supported.

**Example:**
"Find me hotels in Mumbai and give me information about Taj Hotel."

This request requires both structured database retrieval (hotel discovery) and knowledge-base retrieval (hotel information). The current intent-routing architecture cannot reliably execute and combine both workflows in one response.

Users should submit such requests as separate queries for now.

---

> [!WARNING]
> **Current Implementation Scope**
>
> ORLENA is currently designed as a local, single-user application. Session-isolated conversation history, persistent chat storage, and mixed-intent query orchestration are not supported in the current implementation.

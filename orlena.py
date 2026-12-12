# ------ 1. Imports --------------------
import os
import json
import traceback
from datetime import datetime
from typing import Optional

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    pipeline
)
from peft import PeftModel

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from database import get_connection

from prompts import (
    RAG_PROMPT_TEMPLATE,
    TOOL_SELECTION_PROMPT_TEMPLATE
)
# --------------------------------------

# ------ 2. Paths ----------------------
INTENT_BASE = 'distilbert-base-uncased'
ORLENA_INTENT_ROUTER = 'models/Orlena_Intent_Router_Lora'

GENLLM = "Qwen/Qwen2.5-3B-Instruct"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name = EMBEDDING_MODEL)
# --------------------------------------

# ------ 3. Device Configuration -------
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
# --------------------------------------

# ------ 4. Load Models ----------------
# ORLENA INTENT ROUTER
print("Loading ORLENA Intent Router.....")
intent_tokenizer = AutoTokenizer.from_pretrained(INTENT_BASE)
intent_base_model = AutoModelForSequenceClassification.from_pretrained(INTENT_BASE, num_labels = 4)
orlena_intent_router = PeftModel.from_pretrained(
    intent_base_model,
    ORLENA_INTENT_ROUTER
).to(device)
orlena_intent_router.eval()
ID2LABEL = {
    0: "GENERAL",
    1: "RAG_QUERY",
    2: "TOOL_CALLING",
    3: "OUT_OF_SCOPE"
}
print("ORLENA Intent Router loaded....")
os.system('clear')

# ORLENA GenLLM
print("Loading ORLENA GenLLM.....")
genLLM_tokenizer = AutoTokenizer.from_pretrained(GENLLM)
genLLM = AutoModelForCausalLM.from_pretrained(
    GENLLM,
    dtype = torch.float16,
    local_files_only = True
).to(device)
genLLM.eval()

generator = pipeline(
    'text-generation',
    model = genLLM,
    tokenizer = genLLM_tokenizer,
    max_new_tokens = 512,
    return_full_text = False
)
os.system('clear')

def generate_response(prompt: str) -> str:
    """Generate a response using ORLENA GenLLM."""
    response = generator(prompt)

    return response[0]["generated_text"].strip()
# --------------------------------------

# ----- Intent Classification ----------
def classify_intent(message: str) -> dict:
    """Predict the intent of a user message."""
    inputs = intent_tokenizer(
        message,
        return_tensors = 'pt',
        truncation = True,
        padding = True
    ).to(device)

    with torch.no_grad():
        outputs = orlena_intent_router(**inputs)
        predicted_id = torch.argmax(outputs.logits, dim = 1).item()

    return {
        "intent": ID2LABEL[predicted_id],
    }
# -------------------------------------

# -------- Retrieve Context (RAG) --------
vector_db = Chroma(
    collection_name = 'hotels_info',
    embedding_function = embeddings,
    persist_directory = 'Orlena_KB'
)

def generate_rag_answer(question: str):
    """Retrieve hotel information and generate a grounded answer."""
    # 1. Retrieving Chunks
    yield {
        "type": "activity",
        "stage": "retrieving",
        "status": "pending",
        "title": "Retrieving relevant chunks......"
    }

    retrieved_docs = vector_db.similarity_search(
        question,
        k=10
    )

    yield {
        "type": "activity",
        "stage": "retrieving",
        "status": "done"
    }

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # 2. Response
    yield {
        "type": "activity",
        "stage": "generating",
        "status": "pending",
        "title": "Generating response......."
    }
    yield {
        "type": "activity",
        "stage": "generating",
        "status": "done"
    }

    if not context.strip():
        yield {
            "type": "response",
            "content": "I couldn't find relevant information in the hotel knowledge base."

        }

    prompt = RAG_PROMPT_TEMPLATE.format(
        retrieved_context=context,
        user_question=question
    )

    messages = [
        {"role": "user", "content": prompt}
    ]

    formatted_prompt = genLLM_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    response = generator(formatted_prompt)

    answer = response[0]["generated_text"].strip()

    yield {
        "type": "response",
        "content": answer
    }

# -----------------------------------------

# ========== TOOLS ========================
@tool
def search_hotels(
    hotel_name: Optional[str] = None,
    location: Optional[str] = None,
    star_rating: Optional[int] = None
):
    """
    Search for hotels using hotel name, location, or star rating.

    All filters are optional. Multiple filters can be combined.
    Returns matching hotel details.
    """

    query = """
        SELECT hotel_id, hotel_name, location, star_rating
        FROM hotels
    """

    conditions = []
    params = []

    if hotel_name:
        conditions.append("hotel_name LIKE ?")
        params.append(f"%{hotel_name}%")

    if location:
        conditions.append("location LIKE ?")
        params.append(f"%{location}%")

    if star_rating is not None:
        if not 1 <= star_rating <= 5:
            return {"error": "Star rating must be between 1 and 5."}

        conditions.append("star_rating = ?")
        params.append(star_rating)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY hotel_name"

    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)

            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description]

            results = [
                dict(zip(columns, row))
                for row in rows
            ]

            return results if results else {
                "message": "No matching hotels found."
            }

    except Exception as e:
        return {"error": f"Hotel search failed: {str(e)}"}


@tool
def check_availability(
    hotel_name: str,
    room_name: str,
    check_in: str,
    check_out: str,
    rooms_required: int = 1
):
    """
    Check room availability for a hotel and room category
    over a specified date range.

    Dates must be provided in DD-MM-YYYY format.
    Rooms required defaults to 1.
    """

    try:
        check_in = datetime.strptime(
            check_in, "%d-%m-%Y"
        ).date().isoformat()

        check_out = datetime.strptime(
            check_out, "%d-%m-%Y"
        ).date().isoformat()

        if check_out <= check_in:
            return {"error": "Check-out must be after check-in."}

        query = """
            SELECT ri.available_rooms
            FROM hotels h
            JOIN room_types rt
                ON h.hotel_id = rt.hotel_id
            JOIN room_inventory ri
                ON rt.room_type_id = ri.room_type_id
            WHERE h.hotel_name LIKE ?
            AND rt.room_name LIKE ?
            AND ri.date >= ?
            AND ri.date < ?
        """

        with get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute(
                query,
                (
                    f"%{hotel_name}%",
                    f"%{room_name}%",
                    check_in,
                    check_out
                )
            )

            results = cursor.fetchall()

        if not results:
            return {
                "available": False,
                "message": "No inventory found for the requested dates."
            }

        available = all(
            row[0] >= rooms_required for row in results
        )

        return {
            "available": available,
            "hotel": hotel_name,
            "room_type": room_name,
            "rooms_required": rooms_required,
            "message": (
                "Rooms are available."
                if available
                else "Insufficient rooms available."
            )
        }

    except ValueError:
        return {
            "error": "Invalid date format. Use DD-MM-YYYY."
        }

    except Exception as e:
        return {"error": str(e)}

# =========================================
tools = [search_hotels, check_availability]
available_tools = {
    t.name: t for t in tools
}
tool_descriptions = [
    {
        "name": t.name,
        "description": t.description,
        "arguments": t.args
    }
    for t in tools
]
TOOL_SYSTEM_PROMPT = TOOL_SELECTION_PROMPT_TEMPLATE.format(
        tool_descriptions = json.dumps(tool_descriptions, indent = 2),
)

# ============= ORLENA Agent ==================================
def agent(user_query):
    messages = [
        {"role": "system", "content": TOOL_SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]

    # 1. Selecting available tool
    yield {
        "type": "activity",
        "stage": "selecting",
        "status": "pending",
        "title": "Selecting available Tool....."
    }

    prompt = genLLM_tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True
    )

    response = generate_response(prompt)

    try:
        decision = json.loads(response)
    except json.JSONDecodeError:
        yield {
            "type": "response",
            "content": "Could not parse model response."
        }
        return

    tool_name = decision.get("tool")

    yield {
        "type": "activity",
        "stage": "selecting",
        "status": "done"
    }

    # Handle direct answer
    if tool_name is None:
        yield {
            "type": "activity",
            "stage": "generating",
            "status": "pending",
            "title": "Generating response......"
        }
        yield {
            "type": "activity",
            "stage": "generating",
            "status": "done"
        }
        yield {
            "type": "response",
            "content": decision.get("answer", "No answer provided")
        }
        return

    if tool_name not in available_tools:
        yield 
        {
            "type": "response",
            "content": "Tool unavailable"
        }
        return

    # 2. Extracting arguments
    yield {
        "type": "activity",
        "stage": "extracting",
        "status": "pending",
        "title": "Extracting Arguments....."
    }

    arguments = decision.get("arguments", {})

    if not isinstance(arguments, dict):
        yield {
            "type": "response",
            "content": "Invalid tool arguments."
        }
        return 

    yield {
        "type": "activity",
        "stage": "extracting",
        "status": "done"
    }

    # 3. Executing Tool
    yield {
        "type": "activity",
        "stage": "executing",
        "status": "pending",
        "title": "Executing Tool......",
        "content": f"Tool: {tool_name}\nArguments: {arguments}"
    }

    try:
        result = available_tools[tool_name].invoke(arguments)
    except Exception as error:
        yield {
            "type": "response",
            "content": f"Tool execution failed: {error}"
        }
        return

    yield {
        "type": "activity",
        "stage": "executing",
        "status": "done"
    }

    # 4. Generating final response
    yield {
        "type": "activity",
        "stage": "generating",
        "status": "pending",
        "title": "Generating response....."
    }

    final_messages = [
        {
            "role": "system",
            "content": (
                "Answer the user's question using the tool result. "
                "Do not invent information."
            )
        },
        {
            "role": "user",
            "content": (
                f"Original query: {user_query}\n"
                f"Tool result: {result}"
            )
        }
    ]

    final_prompt = genLLM_tokenizer.apply_chat_template(
        final_messages,
        tokenize = False,
        add_generation_prompt = True
    )

    final_answer = generate_response(final_prompt)

    yield {
        "type": "activity",
        "stage": "generating",
        "status": "done"
    }

    yield {
        "type": "response",
        "content": final_answer
    }

# =============================================================

# ------ 5. Main ORLENA Pipeline --------
def handle_message(message: str):
    """Main entry point for ORLENA."""

    try:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty.")

        classification = classify_intent(message)
        intent = classification["intent"]

        # Send intent information to the UI
        yield {"type": "intent", "content": intent}

        # RAG
        if intent == "RAG_QUERY":
            yield from generate_rag_answer(message)

        elif intent == "GENERAL":
            yield {
                "type": "response",
                "content": "Hello! I'm ORLENA, your AI hotel discovery and booking assistant."
            }

        elif intent == "TOOL_CALLING":
            answer = agent(message)
            yield from agent(message)

        elif intent == "OUT_OF_SCOPE":
            yield {
                "type": "response",
                "content": "I'm sorry, I can only assist with hotel-related queries."
            }

    except Exception:
        traceback.print_exc()
        yield {
            "type": "response",
            "content": "I couldn't process your request. Try again."
        }

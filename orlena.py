# ------ 1. Imports --------------------
import os
import time
import json
import traceback

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    pipeline
)
from peft import PeftModel

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from tools import search_hotels, check_availability, get_room_price, book_room, confirm_booking

from prompts import (
    GENERAL_PROMPT_TEMPLATE,
    OUT_OF_SCOPE_PROMPT_TEMPLATE,
    RAG_PROMPT_TEMPLATE,
    ReAct_Prompt_Template
)

from rag_helpers import (
    display_retrieved_chunks,
    decompose_query_single_step
)
# --------------------------------------

# ------ 2. Paths ----------------------
INTENT_BASE = 'distilbert-base-uncased'
ORLENA_INTENT_ROUTER = 'models/Orlena_Intent_Router_Lora'

GENLLM_BASE = "Qwen/Qwen2.5-3B-Instruct"
Orlena_Adapter = "models/Orlena_GenLLM_v2"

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
intent_tokenizer = AutoTokenizer.from_pretrained(INTENT_BASE, local_files_only = True)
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
genLLM_base = AutoModelForCausalLM.from_pretrained(
    GENLLM_BASE,
    dtype = torch.float16,
    local_files_only = True
).to(device)
genLLM = PeftModel.from_pretrained(
    genLLM_base,
    Orlena_Adapter
).to(device)
genLLM_tokenizer = AutoTokenizer.from_pretrained(Orlena_Adapter)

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

chat_history = []

def generate_rag_answer(question: str):
    """Retrieve hotel information and generate a grounded answer."""
    rag_start = time.perf_counter()

    # 1. Query Decomposition
    yield {
        "type": "activity",
        "stage": "retrieving",
        "status": "pending",
        "title": "Decomposing query and retrieving relevant chunks...."
    }

    retrieval_start = time.perf_counter()

    sub_queries = decompose_query_single_step(
        question,
        genLLM_tokenizer,
        generator
    )

    print(f"Original Query: {question}")
    print(f"Generated Sub-Queries: {sub_queries}")

    # 2. Retrieve Documents for each Sub-Query
    retrieved_docs = []

    for sub_query in sub_queries:
        results = vector_db.similarity_search(
            sub_query,
            k = 10
        )
        retrieved_docs.extend(results)

    # 3. Deduplicate Retrieved Documents
    retrieved_docs = list({
        doc.page_content: doc for doc in retrieved_docs
    }.values())
    
    retrieval_time = time.perf_counter() - retrieval_start

    display_retrieved_chunks(retrieved_docs)

    yield {
        "type": "activity",
        "stage": "retrieving",
        "status": "done"
    }

    # 4. Prepare context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Format chat history
    if chat_history:
        history_text = '\n'.join(
            [f"{msg['role'].upper()}: {msg['content']}" for msg in chat_history]
        )
    else:
        history_text = "None"

    if not context.strip():
        yield {
            "type": "response",
            "content": "I couldn't find relevant information in the hotel knowledge base."

        }
        return

    # 5. Generate response
    yield {
        "type": "activity",
        "stage": "generating",
        "status": "pending",
        "title": "Generating response..."
    }

    prompt_start = time.perf_counter()

    prompt = RAG_PROMPT_TEMPLATE.format(
        retrieved_context = context,
        user_question = question,
        history_text = history_text
    )

    messages = [
        {"role": "user", "content": prompt}
    ]

    formatted_prompt = genLLM_tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True
    )

    prompt_time = time.perf_counter() - prompt_start

    yield {
        "type": "activity",
        "stage": "generating",
        "status": "done"
    }

    generation_start = time.perf_counter()
    response = generator(formatted_prompt)
    generation_time = time.perf_counter() - generation_start

    answer = response[0]["generated_text"].strip()

    total_time = time.perf_counter() - rag_start

    print("\n========== RAG LATENCY ==========")
    print(f"Retrieval Latency       : {retrieval_time:.4f} sec")
    print(f"Prompt Formatting       : {prompt_time:.4f} sec")
    print(f"LLM Generation          : {generation_time:.4f} sec")
    print("---------------------------------")
    print(f"Total RAG Latency       : {total_time:.4f} sec")
    print(f"Generated Sub-Queries    : {len(sub_queries)}")
    print(f"Retrieved Chunks        : {len(retrieved_docs)}")
    print("=================================\n")

    chat_history.append({'role': 'user', 'content': question})
    chat_history.append({'role': 'assistant', 'content': answer})

    yield {
        "type": "response",
        "content": answer
    }

# -----------------------------------------

tools = [search_hotels, check_availability, get_room_price, book_room]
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
ReAct_Prompt = ReAct_Prompt_Template.format(
        tool_descriptions = json.dumps(tool_descriptions, indent = 2),
)

# ============= ORLENA Agent ==================================
def log_agent_latency(agent_start):
    agent_latency = time.perf_counter() - agent_start
    print(f"\nTotal Agent Execution Time: {agent_latency:.4f} sec")

def agent(user_query):
    agent_start = time.perf_counter()
    max_steps = 5
    history = []

    for step in range(max_steps):

        # 1. Establish conversation
        messages = [
            {"role": "system", "content": ReAct_Prompt},
            {
                "role": "user",
                "content": f"""
                    Original Query: {user_query}

                    Previous actions and observations:
                    {json.dumps(history, indent = 2)}

                    Decide the next action.
                """
            }
        ]

        # 2. Generate next decision
        prompt = genLLM_tokenizer.apply_chat_template(
            messages,
            tokenize = False,
            add_generation_prompt = True
        )

        yield {
            "type": "activity",
            "stage": "selecting",
            "status": "pending",
            "title": f"Selecting next action (Step {step + 1})...."
        }

        response = generator(prompt)[0]["generated_text"].strip()

        yield {
            "type": "activity",
            "stage": "selecting",
            "status": "done",
            "title": f"Selecting next action (Step {step + 1})...."
        }

        # 3. Parse JSON
        try:
            decision = json.loads(response)
        except json.JSONDecodeError:
            log_agent_latency(agent_start)

            yield {
                "type": "response",
                "content": "Couldn't process this. Try again."
            }
            return
        
        action = decision.get("action")

        print("LLM Decision:", decision)
        print("Selected Action:", action)
        print("Available Tools:", list(available_tools.keys()))
        print("-" * 40)

        # 4. Check if the agent wants to finish
        if action == "finish":
            
            final_answer = decision.get(
                "answer",
                "No answer provided."
            )

            log_agent_latency(agent_start)

            yield {
                "type": "response",
                "content": final_answer
            }
            return

        # 5. Validate selected tool
        if action not in available_tools:
            log_agent_latency(agent_start)

            yield {
                "type": "response",
                "content": "Tool not unavailable."
            }
            return

        arguments = decision.get("arguments", {})

        if not isinstance(arguments, dict):
            log_agent_latency(agent_start)

            yield {
                "type": "response",
                "content": "The agent extracted invalid tool arguments."
            }
            return 

        # 6. Execute selected tool
        yield {
            "type": "activity",
            "stage": "executing",
            "status": "pending",
            "title": f"Executing selected tool: {action}...."
        }

        try:
            result = available_tools[action].invoke(arguments)

            yield {
                "type": "activity",
                "stage": "executing",
                "status": "done",
                "title": "Executing selected tool...."
            }

            # 7. Handle booking confirmation
            if (
                action == "book_room"
                and isinstance(result, dict)
                and result.get("status") == "awaiting_confirmation"
            ):
                booking_details = result["booking_details"]

                # Pause agent and request user confirmation
                user_decision = yield {
                    "type": "confirmation",
                    "booking_details": booking_details
                }

                if user_decision == "confirm":
                    # Complete booking after confirmation
                    result = confirm_booking(booking_details)
                    print("\nCONFIRM BOOKING RESULT:", result)

                elif user_decision == "cancel":
                    result = {
                        "status": "cancelled",
                        "message": "Booking Cancelled."
                    }

                else:
                    log_agent_latency(agent_start)

                    yield {
                        "type": "response",
                        "content": "Invalid booking confirmation decision."
                    }
                    return

            # 8. Store tool observation
            history.append({
                "action": action,
                "arguments": arguments,
                "observation": result
            })

        except Exception as error:

            history.append({
                "action": action,
                "arguments": arguments,
                "error": str(error)
            })

            yield {
                "type": "activity",
                "stage": "executing",
                "status": "done",
                "title": "Executing selected tool...."
            }
    log_agent_latency(agent_start)

    yield {
        "type": "response",
        "content": "Maximum reasoning steps reached. You can try simplifying your request."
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
            prompt = GENERAL_PROMPT_TEMPLATE.format(
                user_question = message
            )

            messages = [{"role": "user", "content": prompt}]

            formatted_prompt = genLLM_tokenizer.apply_chat_template(
                messages,
                tokenize = False,
                add_generation_prompt = True
            )

            answer = generate_response(formatted_prompt)

            yield {
                "type": "response",
                "content": answer
            }

        elif intent == "TOOL_CALLING":
            yield {
                "type": "agent",
                "generator": agent(message)
            }

        elif intent == "OUT_OF_SCOPE":
            prompt = OUT_OF_SCOPE_PROMPT_TEMPLATE.format(
                user_question = message
            )

            messages = [{"role": "user", "content": prompt}]

            formatted_prompt = genLLM_tokenizer.apply_chat_template(
                messages,
                tokenize = False,
                add_generation_prompt = True
            )

            answer = generate_response(formatted_prompt)

            yield {
                "type": "response",
                "content": answer
            }

    except Exception:
        traceback.print_exc()
        yield {
            "type": "response",
            "content": "I couldn't process your request. Try again."
        }

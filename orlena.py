# ------ 1. Imports --------------------
import os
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

from prompts import (
    RAG_PROMPT_TEMPLATE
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

def generate_rag_answer(question: str) -> str:
    """Retrieve hotel information and generate a grounded answer."""

    retrieved_docs = vector_db.similarity_search(
        question,
        k=4
    )

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    if not context.strip():
        return "I couldn't find relevant information in the hotel knowledge base."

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

    return answer
# -----------------------------------------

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
            answer = generate_rag_answer(message)
            yield {"type": "response", "content": answer}

        elif intent == "GENERAL":
            yield {
                "type": "response",
                "content": "Hello! I'm ORLENA, your AI hotel discovery and booking assistant."
            }

        elif intent == "TOOL_CALLING":
            yield {
                "type": "response",
                "content": "Hotel search and booking functionality is coming soon."
            }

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

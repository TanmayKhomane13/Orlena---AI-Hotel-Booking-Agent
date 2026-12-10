# ------ 1. Imports --------------------
import os
import traceback
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from peft import PeftModel

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
# --------------------------------------

# ------ 2. Paths ----------------------
INTENT_BASE = 'distilbert-base-uncased'
ORLENA_INTENT_ROUTER = 'models/Orlena_Intent_Router_Lora'
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# --------------------------------------

# ------ 3. Device Configuration -------
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
# --------------------------------------

# ------ 4. Load Models ----------------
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

# ------ 5. Main ORLENA Pipeline --------
def handle_message(message: str):
    """
    Main entry point for ORLENA.
    """
    try:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty.")
        classification = classify_intent(message)
        intent = classification['intent']

        yield intent

    except Exception:
        traceback.print_exc()
        yield (
            "I couldn't process your request. "
            "Try again."
        )

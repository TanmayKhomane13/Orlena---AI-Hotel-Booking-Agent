import json

def display_retrieved_chunks(retrieved_docs):
    """
    Display the retrieved chunks in their original ranking order.
    Used for Precision@K and Recall@K evaluation.
    """

    print("\n========== RETRIEVED CHUNKS ==========")

    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n--- Rank {i} ---")
        print(f"Metadata: {doc.metadata}")
        print(f"Content:\n{doc.page_content}")

    print(f"\nTotal Retrieved Chunks: {len(retrieved_docs)}")
    print("======================================\n")

def decompose_query_single_step(query: str, tokenizer, generator) -> list[str]:
    system_prompt = (
        "You are a query decomposition assistant. Your job is to break complex"
        " user questions into independent sub_queries for vector retrieval."
    )
    user_prompt = f"""
    Decompose the following question into 2-4 distinct,
    independent sub-queries for searching a hotel knowledge base.

    Return ONLY a valid JSON array of strings:
    ["sub_query_1", "sub_query_2"]

    If the question is simple and does not need decomposition,
    return it as a single-element array.

    Original Question: {query}
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True
    )

    raw_output = generator(prompt)[0]["generated_text"].strip()

    try:
        sub_queries = json.loads(raw_output)
        if isinstance(sub_queries, list):
            return sub_queries
    except json.JSONDecodeError:
        pass

    return [query]


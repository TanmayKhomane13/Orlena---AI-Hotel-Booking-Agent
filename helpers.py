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
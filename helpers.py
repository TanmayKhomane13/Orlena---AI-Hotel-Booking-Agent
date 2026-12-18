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

def display_all_kb_chunks(vector_db):
    """
    Display every chunk stored in the ChromaDB collection.
    Used to identify all relevant chunks for Recall@K.
    """

    results = vector_db.get(
        include = ["documents", "metadatas"]
    )

    ids = results["ids"]
    documents = results["documents"]
    metadatas = results["metadatas"]

    print("\n========== ALL KNOWLEDGE BASE CHUNKS ==========")

    for i, (chunk_id, document, metadata) in enumerate(
        zip(ids, documents, metadatas), 1
    ):
        print(f"\n--- Chunk {i} | ID: {chunk_id} ---")
        print(f"Metadata: {metadata}")
        print(f"Content:\n{document}")

    print(f"\nTotal Knowledge Base Chunks: {len(ids)}")
    print("================================================\n")
import os
import re
import csv
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import mock_llm
from llm_client import call_llm

POLICY_DIR = "data/policies"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping chunks."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_index(size=400, overlap=60):
    """Build an in-memory Chroma vector database."""
    client = chromadb.Client()
    embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.create_collection(
        name="policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding
    )

    ids, documents, metadatas = [], [], []

    for filename in sorted(os.listdir(POLICY_DIR)):
        if not filename.endswith(".txt"):
            continue
        with open(os.path.join(POLICY_DIR, filename), encoding="utf-8") as file:
            text = file.read()

        for number, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{filename}_{number}")
            documents.append(chunk)
            metadatas.append({"source": filename, "chunk": number})

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def retrieve(collection, query, k=3):
    """Retrieve the most relevant policy chunks."""
    result = collection.query(query_texts=[query], n_results=k)
    matches = []
    for i, document in enumerate(result["documents"][0]):
        matches.append({
            "source": result["metadatas"][0][i]["source"],
            "similarity": 1 - result["distances"][0][i],
            "text": document
        })
    return matches


def answer(collection, question, threshold=0.32):
    """Answer a question using retrieved policy context."""
    matches = retrieve(collection, question)

    if matches[0]["similarity"] < threshold:
        return "I don't have enough information to answer that."

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}" for item in matches
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer only using the supplied policy context. "
                "If the answer is not in the context, say you do not have enough information."
            )
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"
        }
    ]
    return call_llm(messages)


def run_task4():
    """Evaluate the policy retrieval and grounded assistant."""
    print("Building policy index...")
    collection = build_index()

    questions = pd.read_csv("data/raw/policy_eval.csv")
    results = []

    for _, row in questions.iterrows():
        question = str(row["question"])
        expected = str(row["expected_file"])

        matches = retrieve(collection, question)
        grounded = answer(collection, question)

        ungrounded = call_llm([
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {"role": "user", "content": question}
        ])

        results.append({
            "question": question,
            "expected_file": expected,
            "top1_source": matches[0]["source"],
            "top1_similarity": matches[0]["similarity"],
            "hit_at_3": int(any(m["source"] == expected for m in matches)),
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    output = "outputs/rag_eval.csv"
    pd.DataFrame(results).to_csv(output, index=False)

    print("\nRAG EVALUATION")
    print("Questions:", len(results))
    print("Top 3 correct:", sum(r["hit_at_3"] for r in results))
    print("Saved:", output)


if __name__ == "__main__":
    run_task4()
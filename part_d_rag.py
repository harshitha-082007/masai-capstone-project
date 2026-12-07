
import os
import re
import pandas as pd
import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
import mock_llm
from llm_client import call_llm

POLICY_DIR = "data/policies"


def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping chunks."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_index():
    """Build a Chroma index using local TF-IDF embeddings."""
    global vectorizer

    ids, documents, metadata = [], [], []

    for filename in sorted(os.listdir(POLICY_DIR)):
        if filename.endswith(".txt"):
            with open(os.path.join(POLICY_DIR, filename), encoding="utf-8") as f:
                content = f.read()

            for number, chunk in enumerate(chunk_text(content)):
                ids.append(f"{filename}_{number}")
                documents.append(chunk)
                metadata.append({"source": filename, "chunk": number})

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents).toarray()

    client = chromadb.Client()
    collection = client.create_collection(
        name="policy_assistant",
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadata,
        embeddings=vectors.tolist()
    )

    print("Policy chunks:", len(documents))
    return collection


def retrieve(collection, question, k=3):
    """Retrieve the three most relevant policy chunks."""
    query_vector = vectorizer.transform([question]).toarray()[0]

    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=min(k, collection.count())
    )

    matches = []
    for i, document in enumerate(result["documents"][0]):
        matches.append({
            "source": result["metadatas"][0][i]["source"],
            "similarity": 1 - result["distances"][0][i],
            "text": document
        })

    return matches


def answer(collection, question, threshold=0.32):
    """Generate an answer using retrieved policy context."""
    matches = retrieve(collection, question)

    if matches[0]["similarity"] < threshold:
        return "I don't have enough information to answer that."

    context = "\n\n".join(
        f"[{m['source']}]\n{m['text']}" for m in matches
    )

    return call_llm([
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer only using the supplied policy "
                "context. Do not invent information."
            )
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"
        }
    ])


def run_task4():
    """Evaluate policy retrieval and grounded answers."""
    collection = build_index()
    questions = pd.read_csv("data/raw/policy_eval.csv")
    results = []

    mock_llm.reset()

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

    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(results).to_csv("outputs/rag_eval.csv", index=False)

    print("Questions:", len(results))
    print("Top 3 correct:", sum(r["hit_at_3"] for r in results))
    print("Saved: outputs/rag_eval.csv")


if __name__ == "__main__":
    run_task4()

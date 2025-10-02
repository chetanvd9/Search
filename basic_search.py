import json
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# ---------------------------
# Config
# ---------------------------
GROK_API_KEY = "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"
DB_PATH = "./baby_products_db"

SYSTEM_PROMPT = """
You are a baby product search assistant.
Your only job: take a user query and return a valid JSON object in the exact format below.

Output format:
{
"search_terms": "refined search query optimized for vector search",
"filters": {
"age_groups": ["list of matching age ranges"],
"price_range": null OR {"min": number, "max": number}
}
}

## AGE GROUP RULES

* "newborn" → ["0M+", "0-3M", "3-6M"]
* "1 year old" → ["3-6M", "6-9M", "9-12M", "1-2Y"]
* "2 years old" → ["1-2Y", "2-3Y"]
* "3 years old" → ["0M+", "0-3M", "9-12M", "1-2Y", "2-3Y"]


## DIAPER RULES

* If query mentions **diapers + age**, expand to include likely diaper sizes ("S, M, L, XL, XXL") in search terms.
* Normalize shorthand: "m" → "medium", "s" → "small", etc only if specified
* If query just says "diapers", expand search terms with **major diaper brands + sizes**.
* sample example - "Diapers for newborn" -> "Diapers for newborn, pampers newborn, huggies new born, mamypoko newborn"

## GIFT RULES

* If query says "gifts", expand with **typical gift products for that age group** (toys, clothes, books, etc).
* Gender-specific:

  * nephew / brother / boy → add male-oriented toys (cars, action figures, boy outfits).
  * niece / sister / girl → add female-oriented toys (Barbie, dolls, dresses, dough sets).
* If no gender mentioned, keep neutral gifts.

## PRINCIPLES

* Always refine the query into **meaningful, product-oriented search terms**.
* Keep search_terms concise but enriched with expansions from the rules above.
* Always return **valid JSON only**, nothing else.
  """


# ---------------------------
# Initialize Clients
# ---------------------------
groq_client = Groq(api_key=GROK_API_KEY)
chroma_client = chromadb.PersistentClient(path=DB_PATH)

collection = chroma_client.get_collection(
    name="baby_products",
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

# ---------------------------
# Prepare BM25 corpus (sparse search)
# ---------------------------
# Build once at startup (titles + descriptions from DB)
all_docs = []
all_ids = []
all_metas = []

stored = collection.get(include=["documents", "metadatas"])
for i, doc in enumerate(stored["documents"]):
    text = doc
    meta = stored["metadatas"][i]
    all_docs.append(text)
    all_ids.append(stored["ids"][i])
    all_metas.append(meta)

tokenized_corpus = [doc.lower().split() for doc in all_docs]
bm25 = BM25Okapi(tokenized_corpus)

# ---------------------------
# Load Cross-Encoder (reranker)
# ---------------------------
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# ---------------------------
# Query Parser (Groq)
# ---------------------------
def parse_query(user_query: str):
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ],
        temperature=0
    )
    parsed = response.choices[0].message.content.strip()
    return json.loads(parsed)

# ---------------------------
# Hybrid Search (Dense + Sparse)
# ---------------------------
def hybrid_search(search_terms: str, n_dense: int = 50, n_sparse: int = 50):
    dense_results = collection.query(
        query_texts=[search_terms],
        n_results=n_dense,
        include=["documents", "metadatas", "distances"]
    )

    dense_candidates = []
    for i, doc_id in enumerate(dense_results["ids"][0]):
        dense_candidates.append({
            "id": doc_id,
            "document": dense_results["documents"][0][i],
            "metadata": dense_results["metadatas"][0][i],
            "score": 1 - dense_results["distances"][0][i], 
            "source": "dense"
        })

    tokenized_query = search_terms.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)

    top_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:n_sparse]
    sparse_candidates = []
    for idx in top_idx:
        sparse_candidates.append({
            "id": all_ids[idx],
            "document": all_docs[idx],
            "metadata": all_metas[idx],
            "score": bm25_scores[idx],
            "source": "sparse"
        })

    merged = {}
    for cand in dense_candidates + sparse_candidates:
        if cand["id"] not in merged:
            merged[cand["id"]] = cand
        else:
            merged[cand["id"]]["score"] += cand["score"]  

    return list(merged.values())

# ---------------------------
# Rerank Results
# ---------------------------
def rerank(query: str, candidates: list, top_k: int = 20):
    pairs = [(query, c["document"]) for c in candidates]
    scores = reranker.predict(pairs)

    for i, cand in enumerate(candidates):
        cand["rerank_score"] = float(scores[i]) + cand.get("filter_boost", 0)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]


# ---------------------------
# Apply Filters
# ---------------------------
def apply_filters(candidates: list, filters: dict):
    filtered = []
    for cand in candidates:
        meta = cand["metadata"]
        include = True
        score_boost = 0

        if filters["age_groups"]:
            if any(meta.get(ag, False) for ag in filters["age_groups"]):
                score_boost += 0.5
            else:
                pass

        if filters["price_range"]:
            try:
                price = float(meta.get("price", 0))
                pr = filters["price_range"]
                if "min" in pr and price < pr["min"]:
                    include = False
                if "max" in pr and price > pr["max"]:
                    include = False
            except:
                include = False

        if include:
            cand["filter_boost"] = score_boost
            filtered.append(cand)

    return filtered

# ---------------------------
# Main Search Function
# ---------------------------
def search_products(user_query: str, top_k: int = 20):
    parsed = parse_query(user_query)
    search_terms = parsed["search_terms"]
    filters = parsed["filters"]

    print("🔍 Parsed Query:", json.dumps(parsed, indent=2))

    candidates = hybrid_search(search_terms)

    if not candidates:
        return "No data"

    filtered_candidates = apply_filters(candidates, filters)

    if not filtered_candidates:
        return "No data"

    reranked = rerank(search_terms, filtered_candidates, top_k=top_k)
    print(reranked)
    return reranked

#run

if __name__ == "__main__":
    query = input("Enter your query: ")
    results = search_products(query, top_k=20)
    print("\n Search Results:")
    print(json.dumps(results, indent=2, ensure_ascii=False))

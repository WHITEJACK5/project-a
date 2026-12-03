import re
import chromadb
from langchain_core.tools import tool

_col = None

def _collection():
    global _col
    if _col is None:
        _col = chromadb.PersistentClient(path="chroma_db").get_collection("policy")
    return _col

ABBR = {
    "default loss guarantee": "DLG",
    "key fact": "KFS Key Fact Statement",
    "lending service provider": "LSP",
    "digital lending app": "DLA",
    "regulated entit": "RE",
    "credit information compan": "CIC",
    "stored": "Storage of data servers located within India",
}
STOP = {"what", "is", "the", "a", "an", "of", "for", "to", "and", "or", "in", "on",
        "by", "how", "should", "must", "when", "which", "does", "do", "are", "be",
        "from", "with", "before", "after", "that", "this", "it", "as", "at", "can",
        "who", "where", "there"}

def _terms(q):
    words = re.findall(r"[a-z]+", q.lower())
    return [w.rstrip("s") for w in words if w not in STOP and len(w) > 2]

def expand(q):
    extra = [v for k, v in ABBR.items() if k in q.lower()]
    return q + " " + " ".join(extra)

@tool
def search_policy(query: str) -> list[dict]:
    """Search the lending policy documents (RBI rules and guidelines).
    Use this for questions about rules, disclosures, data, grievances or digital lending."""
    q = expand(query)
    res = _collection().query(query_texts=[q], n_results=20)
    cands = list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))
    terms = _terms(q)

    def kw(d):
        t = d.lower()
        return sum(w in t for w in terms) / max(len(terms), 1)

    kw_rank = {i: r for r, i in enumerate(sorted(range(len(cands)), key=lambda i: -kw(cands[i][0])))}
    order = sorted(range(len(cands)), key=lambda i: -(1 / (60 + i) + 1 / (60 + kw_rank[i])))
    return [
        {"text": cands[i][0], "source": cands[i][1]["source"],
         "page": cands[i][1]["page"], "distance": round(cands[i][2], 3)}
        for i in order[:4]
    ]
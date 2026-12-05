import re
import chromadb
from langchain_core.tools import tool

_col = None
USE_NEIGHBOURS = True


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
    "complaint": "grievance redressal nodal officer",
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


def _neighbour(src, pno, j):
    ids = [f"{src}-{pno}-{j+1}", f"{src}-{pno}-{j+2}", f"{src}-{pno+1}-0", f"{src}-{pno+1}-1"]
    got = _collection().get(ids=ids, include=["documents"])
    by_id = dict(zip(got["ids"], got["documents"]))
    for i in ids:
        if i in by_id:
            return re.sub(r"^\[[^\]]*\]\s*", "", by_id[i])
    return ""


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
    out = []
    for rank, i in enumerate(order[:6]):
        text, m, dist = cands[i]
        if USE_NEIGHBOURS and rank < 3 and "pno" in m:
            text = text + " " + _neighbour(m["source"], m["pno"], m["j"])
        out.append({"text": text, "source": m["source"], "page": m["page"], "distance": round(dist, 3)})
    return out 
import chromadb
from tools.retrieve import search_policy

col = chromadb.PersistentClient(path="chroma_db").get_collection("policy")
data = col.get(include=["documents", "metadatas"])
hits = [(m["source"], m["page"]) for d, m in zip(data["documents"], data["metadatas"])
        if "fixed deposit" in d.lower()]
print("chunks containing 'fixed deposit':", hits)
res = search_policy.invoke({"query": "In what forms can a default loss guarantee be accepted?"})
print("retrieved:", [(r["source"], r["page"]) for r in res])
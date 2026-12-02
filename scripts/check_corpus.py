import chromadb

col = chromadb.PersistentClient(path="chroma_db").get_collection("policy")
data = col.get(include=["documents", "metadatas"])
for kw in ["cooling-off", "grievance", "key fact", "within india",
           "default loss guarantee", "credit information compan",
           "due diligence", "creditworthiness", "non-performing"]:
    src = [m["source"] for d, m in zip(data["documents"], data["metadatas"]) if kw in d.lower()]
    print(f"{len(src):4d} chunks contain {kw!r}", sorted(set(src)))
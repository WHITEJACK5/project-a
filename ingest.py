import glob, os
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
client = chromadb.PersistentClient(path="chroma_db")
try:
    client.delete_collection("policy")
except Exception:
    pass
col = client.get_or_create_collection("policy")

ids, docs, metas = [], [], []
for path in sorted(glob.glob("data/docs/*.pdf")):
    name = os.path.basename(path)
    title = os.path.splitext(name)[0].replace("_", " ")
    for pno, page in enumerate(PdfReader(path).pages):
        text = page.extract_text() or ""
        for j, chunk in enumerate(splitter.split_text(text)):
            if len(chunk.strip()) < 150:
                continue
            if "...." in chunk:          # table-of-contents lines
                continue
            ids.append(f"{name}-{pno}-{j}")
            docs.append(f"[{title}] {chunk}")
            metas.append({"source": name, "page": pno + 1, "topic": title, "pno": pno, "j": j})

for i in range(0, len(ids), 500):
    col.add(ids=ids[i:i+500], documents=docs[i:i+500], metadatas=metas[i:i+500])
print("chunks stored:", col.count())
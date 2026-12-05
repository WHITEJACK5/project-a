import json, sys
from tools.retrieve import search_policy

path = sys.argv[1] if len(sys.argv) > 1 else "evals/heldout.jsonl"
rows = {r["q"]: r for r in json.load(open(path.replace(".jsonl", "_results.json"), encoding="utf-8"))}
for l in open(path, encoding="utf-8"):
    c = json.loads(l)
    if c.get("refuse"):
        continue
    res = search_policy.invoke({"query": c["q"]})
    text = " ".join(r["text"].lower() for r in res)
    if c.get("all"):
        found = all(k.lower() in text for k in c["all"])
    else:
        found = any(k.lower() in text for k in c["any"])
    ok = rows[c["q"]]["pass"]
    kind = "pass" if ok else ("WRITER miss" if found else "RETRIEVAL miss")
    print(f"{kind:15s} | {c['q']}")
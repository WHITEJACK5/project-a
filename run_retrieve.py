from tools.retrieve import search_policy

tests = [
    ("What is the cooling-off period for digital loans?", "cooling-off"),
    ("How should lenders handle borrower grievances?", "grievance"),
    ("Where must borrower data be stored?", "within india"),
    ("What is the cap on a default loss guarantee?", "five per cent"),
    ("When must a lender report to credit information companies?", "credit information compan"),
    ("What due diligence is needed before hiring a lending service provider?", "due diligence"),
    ("How should a lender assess a borrower's creditworthiness?", "creditworthiness"),
    ("What is a key facts statement?", "key fact"),
    ("What consent must an app get before collecting borrower data?", "consent"),
    ("Which entities do the digital lending directions apply to?", "commercial banks"),
]

hits = 0
for q, kw in tests:
    res = search_policy.invoke({"query": q})[:3]
    pos = next((i for i, r in enumerate(res) if kw in r["text"].lower()), None)
    ok = pos is not None
    hits += ok
    print("\n" + ("OK  " if ok else "MISS"), q, "| keyword at rank", pos + 1 if ok else "-")
    r = res[pos if ok else 0]
    t = r["text"]
    i = t.lower().find(kw) if ok else 0
    print("   ", r["source"], "p", r["page"], "|", t[max(0, i - 120): i + 220].replace("\n", " "))
print("\nkeyword score:", hits, "/", len(tests))
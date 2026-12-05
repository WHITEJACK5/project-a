import os, re, json
from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

from tools.retrieve import search_policy
from tools.risk import LoanInput, score_loan, explain_loan
from sample_loan import SAMPLE_LOAN

MODEL = os.getenv("MODEL", "llama3.2")
MAX_DIST = 1.2   # policy chunks farther than this count as "not found"

llm = ChatOllama(model=MODEL, temperature=0)
llm_json = ChatOllama(model=MODEL, temperature=0, format="json")


class State(TypedDict, total=False):
    question: str
    route: str
    loan: dict
    chunks: list
    risk: dict
    reasons: list
    stated: list
    answer: str
    error: str


# ---------- router (plain rules, so it is fast and predictable) ----------
POLICY_WORDS = ["policy", "rule", "rbi", "guideline", "direction", "regulat", "require",
                "disclos", "grievance", "kyc", "consent", "cooling", "dlg", "kfs", "lsp",
                "allowed", "must", "permitted", "document", "data", "lender"]
LOAN_PHRASES = ["this loan", "my loan", "this borrower", "this applicant",
                "probability of default", "default probability", "how risky", "risk of",
                "risk level", "flagged", "approved", "rejected"]
LOAN_WORDS = ["loan", "borrow", "risk", "default", "fico", "income"]


def route_of(q):
    t = q.lower()
    policy = any(w in t for w in POLICY_WORDS)
    loan = any(p in t for p in LOAN_PHRASES) or (
        bool(re.search(r"\d", t)) and any(w in t for w in LOAN_WORDS))
    if policy and loan:
        return "both"
    if loan:
        return "loan"
    return "policy"


def router(state):
    r = route_of(state["question"])
    print("[router]", r)
    return {"route": r}


# ---------- retrieve ----------
def policy_part(q):
    """For 'both' questions keep only the policy half, e.g. before ', and what does the model say'."""
    parts = re.split(r",?\s+and\s+(?=what|how|is|does|why|which)", q, maxsplit=1, flags=re.I)
    return parts[0].strip(" ?,") + "?"


def retrieve(state):
    q = policy_part(state["question"]) if state["route"] == "both" else state["question"]
    res = search_policy.invoke({"query": q})
    best = min((r["distance"] for r in res), default=99)
    print(f"[retrieve] best distance {best}")
    return {"chunks": res if best <= MAX_DIST else []}


# ---------- score / explain ----------
KEYS = {"loan_amnt": float, "int_rate": float, "annual_inc": float,
        "dti": float, "fico_range_low": int}

EXTRACT_PROMPT = """Extract loan details stated in the text. Reply with JSON using only these keys, and only if the text states them:
loan_amnt (dollars), int_rate (percent), annual_inc (yearly income in dollars), dti (percent), fico_range_low (FICO score).
Use numbers only. If nothing is stated, reply {}.

Text: """


def _num(v):
    return float(str(v).replace("%", "").replace(",", "").replace("$", "").strip())


def _first(pattern, text):
    m = re.search(pattern, text)
    return (float(m.group(1).replace(",", "")), m.span()) if m else (None, None)


def read_loan_fields(q):
    """Rules first (fast, predictable). Returns {field: number} for what the question states."""
    t, found = q.lower(), {}
    v, span = _first(r"(?:income|salary|earn\w*)\D{0,12}(\d[\d,]*(?:\.\d+)?)", t)
    if v is not None:
        found["annual_inc"] = v
        t = t[:span[0]] + " " * (span[1] - span[0]) + t[span[1]:]      # do not reuse as the loan amount
    v, _ = _first(r"fico\D{0,12}(\d{3})\b", t)
    if v is not None:
        found["fico_range_low"] = int(v)
    v, _ = _first(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", t)
    if v is None:
        v, _ = _first(r"(?:rate|interest)\D{0,12}(\d+(?:\.\d+)?)", t)
    if v is not None:
        found["int_rate"] = v
    v, _ = _first(r"dti\D{0,12}(\d+(?:\.\d+)?)", t)
    if v is not None:
        found["dti"] = v
    for pat in (r"\$\s*(\d[\d,]*(?:\.\d+)?)", r"(\d[\d,]*(?:\.\d+)?)\s*(?:dollars?|usd)\b",
                r"loan\s+(?:of|for)\s+(\d[\d,]{2,})"):
        v, _ = _first(pat, t)
        if v is not None:
            found["loan_amnt"] = v
            break
    return found


def build_loan(q):
    loan = dict(SAMPLE_LOAN)
    t = q.lower()
    found = read_loan_fields(q)
    # small model only as a fallback for fields the rules missed, and only for numbers in the question
    missing = [k for k in KEYS if k not in found]
    if missing and re.search(r"\d", q):
        try:
            llm_found = json.loads(llm_json.invoke(EXTRACT_PROMPT + q).content)
        except Exception:
            llm_found = {}
        nums = [float(x.replace(",", "").rstrip(".")) for x in re.findall(r"\d[\d,]*\.?\d*", q)]
        used = list(found.values())
        for k in missing:
            try:
                x = _num(llm_found[k])
            except (KeyError, TypeError, ValueError):
                continue
            if any(abs(x - n) < 1e-6 for n in nums) and x not in used:
                used.append(x)
                found[k] = x
    stated = []
    for k, x in found.items():
        loan[k] = KEYS[k](x)
        stated.append(k)
    if "fico_range_low" in found:
        loan["fico_range_high"] = loan["fico_range_low"] + 4
    # term: read it from the question (the model only knows 36 or 60 months)
    n = 36
    m = re.search(r"(\d+)\s*(year|yr|month)", t)
    if m:
        n = int(m.group(1)) * (1 if m.group(2) == "month" else 12)
        stated.append("term")
    n = 60 if n >= 48 else 36
    loan["term"] = f"{n} months"
    g = re.search(r"\bgrade\s*([a-g])\b", t)
    if g:
        loan["grade"] = g.group(1).upper()
        loan["sub_grade"] = loan["grade"] + "3"
        stated.append("grade")
    if "mortgage" in t:
        loan["home_ownership"] = "MORTGAGE"; stated.append("home_ownership")
    elif re.search(r"\brent(s|ing|er)?\b", t):
        loan["home_ownership"] = "RENT"; stated.append("home_ownership")
    elif re.search(r"\bown(s|ed)?\b|\bhomeowner", t):
        loan["home_ownership"] = "OWN"; stated.append("home_ownership")
    r = loan["int_rate"] / 1200
    if r > 0:
        pay = loan["loan_amnt"] * r / (1 - (1 + r) ** -n)
        loan["installment"] = round(min(2000, max(50, pay)), 2)
    return loan, stated


def score(state):
    loan, stated = build_loan(state["question"])
    try:
        LoanInput(**loan)
        risk = score_loan.invoke({"loan": loan})
    except Exception as e:
        return {"error": f"I couldn't score this loan: {str(e)[:300]}"}
    print("[score] read from question:", stated or "nothing", "|", risk)
    return {"loan": loan, "risk": risk, "stated": stated}


def explain(state):
    if state.get("error"):
        return {}
    try:
        out = explain_loan.invoke({"loan": state["loan"]})
    except Exception as e:
        return {"error": f"I couldn't get the model's reasons: {str(e)[:300]}"}
    return {"reasons": out.get("reasons", [])}


# ---------- answer ----------
def clean(t):
    return re.sub(r"^\[[^\]]*\]\s*", "", t).strip()


def pretty_reason(s):
    m = re.match(r"(.+?)=(.+):([+-][\d.]+)$", s)
    if not m:
        return s
    feat, val, c = m.groups()
    word = "raises" if float(c) > 0 else "lowers"
    return f"{feat.replace('_', ' ')} = {val}: {word} the risk ({c})"


def model_text(state):
    r, l = state["risk"], state["loan"]
    stated = state.get("stated") or []
    if stated:
        note = "Read from your question: " + ", ".join(stated) + ". Everything else is a default."
    else:
        note = "Nothing could be read from your question, so this is the DEFAULT borrower profile."
    out = [f"Model result: probability of default {r['pd']:.1%}, decision {r['decision'].upper()} "
           f"(threshold {r['threshold']:.0%}).",
           f"Loan assessed: ${l['loan_amnt']:,.0f} at {l['int_rate']}% for {l['term']}, "
           f"FICO {l['fico_range_low']}, income ${l['annual_inc']:,.0f}, {l['home_ownership']}.",
           note]
    reasons = state.get("reasons") or []
    if reasons:
        out.append("Why:")
        out += ["- " + pretty_reason(x) for x in reasons]
    out.append("(The model was trained on US LendingClub data.)")
    return "\n".join(out)


def policy_text(state):
    chunks = state.get("chunks") or []
    if not chunks:
        return "I couldn't find this in the policy documents I have, so I won't guess."
    q = policy_part(state["question"]) if state["route"] == "both" else state["question"]
    ctx = "\n\n".join(f"[{i+1}] {clean(c['text'])}" for i, c in enumerate(chunks))
    prompt = ("Answer the question using ONLY the excerpts below. Cite like [1]. "
              "If the excerpts do not contain the answer, reply exactly: "
              "The documents I have do not say. Use at most 4 sentences.\n\n"
              f"EXCERPTS:\n{ctx}\n\nQUESTION: {q}")
    try:
        text = llm.invoke(prompt).content.strip()
    except Exception as e:
        return f"The language model isn't reachable. Is Ollama running? ({str(e)[:100]})"
    return text + "\n\nSources: " + "; ".join(
        f"[{i+1}] {c['source']} p{c['page']}" for i, c in enumerate(chunks))


def answer(state):
    if state.get("error"):
        return {"answer": state["error"]}
    route = state["route"]
    parts = []
    if route in ("policy", "both"):
        parts.append(policy_text(state))
    if route in ("loan", "both") and state.get("risk"):
        parts.append(model_text(state))
    return {"answer": "\n\n".join(parts)}

g = StateGraph(State)
g.add_node("router", router)
g.add_node("retrieve", retrieve)
g.add_node("score", score)
g.add_node("explain", explain)
g.add_node("answer", answer)
g.add_edge(START, "router")
g.add_conditional_edges("router", lambda s: "score" if s["route"] == "loan" else "retrieve",
                        {"retrieve": "retrieve", "score": "score"})
g.add_conditional_edges("retrieve", lambda s: "score" if s["route"] == "both" else "answer",
                        {"score": "score", "answer": "answer"})
g.add_edge("score", "explain")
g.add_edge("explain", "answer")
g.add_edge("answer", END)
app = g.compile()
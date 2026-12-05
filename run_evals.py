import json, time
import sys
try:
    from dotenv import load_dotenv
    load_dotenv()                      # reads LANGSMITH_* keys from .env
except ImportError:
    pass
from agent.graph import app

REFUSE = ["couldn't find", "do not say", "do not contain", "does not contain", "not say"]


def check(case, out):
    ans = out["answer"].lower()
    res = {"route_ok": out["route"] == case["route"]}
    refused = any(p in ans for p in REFUSE)
    if case.get("refuse"):
        res["answer_ok"] = refused
    else:
        has_all = all(k.lower() in ans for k in case.get("all", []))
        has_any = (not case.get("any")) or any(k.lower() in ans for k in case["any"])
        res["answer_ok"] = has_all and has_any and not refused
    res["pass"] = res["route_ok"] and res["answer_ok"]
    return res


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "evals/qa.jsonl"
    path = sys.argv[1] if len(sys.argv) > 1 else "evals/qa.jsonl"
    cases = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = []
    for i, c in enumerate(cases, 1):
        t = time.time()
        out = app.invoke({"question": c["q"]},
                         config={"run_name": f"eval-{i:02d}", "tags": ["eval", c["kind"]]})
        r = check(c, out)
        r.update(kind=c["kind"], q=c["q"], route=out["route"], answer=out["answer"],
                 secs=round(time.time() - t, 1))
        rows.append(r)
        print(("PASS" if r["pass"] else "FAIL"), f"[{out['route']}]", c["q"])

    def pct(rs, key="pass"):
        return f"{sum(x[key] for x in rs)}/{len(rs)}" if rs else "-"

    print("\n===== SCORE =====")
    print("overall      :", pct(rows))
    print("routing only :", pct(rows, "route_ok"))
    for k in ("policy", "loan", "both", "refuse"):
        print(f"{k:13s}:", pct([x for x in rows if x["kind"] == k]))
        json.dump(rows, open(path.replace(".jsonl", "_results.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    bad = [x for x in rows if not x["pass"]]
    if bad:
        print("\n===== FAILURES (first 80 chars of the answer) =====")
        for x in bad:
            print("-", x["q"], "\n   ->", x["answer"][:80].replace("\n", " "))


if __name__ == "__main__":
    main()
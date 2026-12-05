
from dotenv import load_dotenv
load_dotenv()
from agent.graph import app

questions = [
    "What is the cooling-off period for digital loans?",
    "How risky is a 15000 dollar loan at 14% for 5 years with FICO 720?",
    "Which factors push this loan's risk up?",
    "Is this loan acceptable under the lending policy, and why?",
    "What is the capital of France?",
    "What documents does a lender need for a personal loan?",
    "What must a lender check before lending, and what does the model say about a 15000 dollar loan at 14% with FICO 720?",
    "What documents must a lender give the borrower after the loan is signed?",
    "What documents does a lender need for a personal loan?",
]
for q in questions:
    out = app.invoke({"question": q})
    print("\n" + "=" * 80)
    print("Q:", q)
    print("ROUTE:", out["route"])
    print(out["answer"])
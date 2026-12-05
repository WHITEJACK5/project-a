# Project A: Agentic Credit/Fraud Analyst

An agent that answers credit-policy questions from retrieved documents, scores loans with my own risk model, and explains the result with SHAP.

## Architecture

```mermaid
flowchart TD
  Q[User question] --> R{Router}
  R -->|policy| RT[Retrieve policy chunks]
  R -->|loan| SC[Score loan]
  R -->|both| RT
  RT -->|policy only| A[Answer with sources]
  RT -->|both| SC
  SC --> EX[Explain with SHAP]
  EX --> A
```

## Graph state

question, route, loan, chunks, risk, reasons, answer

## Nodes

- **router**: decides policy, loan or both
- **retrieve**: finds the top policy chunks in the vector DB
- **score**: calls my loan-default model through its API
- **explain**: returns the top SHAP features
- **answer**: writes the reply using only retrieved text and real model output

## Sample questions

1. What documents does a lender need for a personal loan?
2. What are the rules on charging fees for loan prepayment?
3. What does the policy say about KYC verification?
4. When must a lender classify a loan as non-performing?
5. How risky is a 3-year loan of 5 lakh rupees at 14% for this borrower?
6. What probability of default does the model give for this loan?
7. Which factors push this loan's risk up?
8. Explain in plain words why this loan was flagged.
9. Is this loan acceptable under the lending policy, and why?
10. What do the guidelines require for a loan with this risk level?

## Status

Design done. Build in progress.

## Evaluation (29 questions, keyword-based checks)

| Check            | First run | After fixes |
| ---------------- | --------- | ----------- |
| Overall          | 25/29     | 28/29       |
| Routing          | 29/29     | 29/29       |
| Policy answers   | 17/20     | 19/20       |
| Loan answers     | 3/4       | 4/4         |
| Both             | 2/2       | 2/2         |
| Correct refusals | 3/3       | 3/3         |

Fixes: (1) loan fields are read with rules first and every answer shows which fields came from the question (the small model had silently scored a default loan); (2) "complaint" now maps to the rules' word "grievance" and the writer sees 6 chunks, not 4; (3) one eval keyword was too strict ("five percent").
Known failure: DLG forms question (see debug note).

Limitations: I tuned on this set, so scores are optimistic. Checks are keyword-based. The risk model was trained on US LendingClub data while the policy documents are Indian. A small local model (llama3.2) writes the policy summaries. Every sample loan is rejected at the model's 5% threshold.

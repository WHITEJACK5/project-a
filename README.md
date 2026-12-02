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

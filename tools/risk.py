import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

API_URL = "http://127.0.0.1:8000/predict"

class LoanInput(BaseModel):
    loan_amnt: float = Field(ge=500, le=40000, description="Loan amount in dollars")
    term: str = Field(description="Loan term, e.g. '36 months'")
    int_rate: float = Field(ge=5, le=35, description="Interest rate in percent")
    installment: float = Field(ge=50, le=2000, description="Monthly payment")
    grade: str = Field(description="Loan grade, A to G")
    sub_grade: str = Field(pattern="^[A-G][1-5]$", description="Sub grade, e.g. B3")
    emp_length: str = Field(description="Employment length, e.g. '5 years'")
    home_ownership: str = Field(description="RENT, MORTGAGE or OWN")
    annual_inc: float = Field(ge=10000, le=500000, description="Yearly income")
    verification_status: str = Field(description="Income verification status")
    purpose: str = Field(description="Loan purpose, e.g. debt_consolidation")
    addr_state: str = Field(pattern="^[A-Za-z]{2}$", description="US state, 2 letters")
    dti: float = Field(ge=0, le=50, description="Debt-to-income ratio")
    delinq_2yrs: int = Field(description="Delinquencies in last 2 years")
    fico_range_low: int
    fico_range_high: int
    inq_last_6mths: int = Field(description="Credit inquiries in last 6 months")
    open_acc: int = Field(description="Open credit accounts")
    revol_bal: float = Field(description="Revolving balance")
    revol_util: float = Field(description="Revolving utilisation in percent")
    total_acc: int = Field(description="Total credit accounts")

@tool
def score_loan(loan: LoanInput) -> dict:
    """Get the default probability for ONE loan from my risk model.
    Use this when the user gives loan details and asks about risk or default."""
    payload = loan.model_dump() if hasattr(loan, "model_dump") else dict(loan)
    r = httpx.post(API_URL, json=payload, timeout=30)
    if r.status_code >= 400:
        raise RuntimeError(f"API said {r.status_code}: {r.text}")
    return r.json()

@tool
def explain_loan(loan: LoanInput) -> dict:
    """Get the default probability AND the top reasons (SHAP features) for ONE loan.
    Use this when the user asks why a loan is risky, rejected or approved."""
    payload = loan.model_dump() if hasattr(loan, "model_dump") else dict(loan)
    r = httpx.post("http://127.0.0.1:8000/explain", json=payload, timeout=30)
    if r.status_code >= 400:
        raise RuntimeError(f"API said {r.status_code}: {r.text}")
    return r.json()
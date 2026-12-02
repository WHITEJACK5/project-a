from tools.risk import score_loan

loan = {
    "loan_amnt": 10000,
    "term": "36 months",
    "int_rate": 12.5,
    "installment": 334.55,
    "grade": "B",
    "sub_grade": "B3",
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "annual_inc": 60000,
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA",
    "dti": 15.0,
    "delinq_2yrs": 0,
    "fico_range_low": 690,
    "fico_range_high": 694,
    "inq_last_6mths": 1,
    "open_acc": 8,
    "revol_bal": 12000,
    "revol_util": 45.0,
    "total_acc": 20,
}
print(score_loan.invoke({"loan": loan}))
from tools.risk import explain_loan
from sample_loan import SAMPLE_LOAN

print(explain_loan.invoke({"loan": SAMPLE_LOAN}))
import pandas as pd
from portable_model import PortableCalibratedXGB

model = PortableCalibratedXGB("export", 5)

sample = pd.DataFrame([{
    "person_age": 28,
    "person_income": 45000,
    "person_home_ownership": "RENT",
    "person_emp_length": 3.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "C",
    "loan_amnt": 10000,
    "loan_int_rate": 13.5,
    "loan_percent_income": 0.22,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4,
}])

print(model.predict_proba(sample))
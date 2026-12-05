import os
p = "credit_risk_model.pkl"
print(os.path.abspath(p), os.path.getsize(p))
with open(p, "rb") as f:
    print(f.read(60))
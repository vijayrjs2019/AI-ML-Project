import joblib
import numpy as np
import xgboost as xgb


class PortableCalibratedXGB:
    def __init__(self, folder="export", n_folds=5):
        self.parts = []
        for i in range(n_folds):
            prep = joblib.load(f"{folder}/prep_{i}.pkl")
            cal = joblib.load(f"{folder}/cal_{i}.pkl")
            booster = xgb.Booster()
            booster.load_model(f"{folder}/xgb_{i}.ubj")
            self.parts.append((prep, booster, cal))

    def predict_proba(self, X):
        probs = []
        for prep, booster, cal in self.parts:
            raw = booster.predict(xgb.DMatrix(prep.transform(X)))
            probs.append(cal.predict(raw))
        p1 = np.mean(probs, axis=0)
        return np.column_stack([1 - p1, p1])
import json
import os
import shutil
from datetime import datetime

import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from database import init_db, get_verified_complaints

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CampusVoice-Retraining")

os.makedirs("models/archive", exist_ok=True)


def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0)),
    ])


def load_training_data():
    base = pd.read_csv("data/complaints.csv")[["complaint_text", "category", "priority"]]

    verified = get_verified_complaints()
    if verified:
        v = pd.DataFrame(verified)
        v["complaint_text"] = (
            v["title"].fillna("") + ". " + v["description"].fillna("") + " in " + v["location"].fillna("")
        )
        v = v.rename(columns={"final_category": "category", "final_priority": "priority"})
        v = v[["complaint_text", "category", "priority"]]
        # Verified data ko 3 baar repeat karte hain taaki real data ka weight zyada rahe
        data = pd.concat([base, v, v, v], ignore_index=True)
    else:
        data = base

    return data, len(verified)


def retrain_target(target, data, n_verified):
    X, y = data["complaint_text"], data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    new_model = build_model()
    new_model.fit(X_train, y_train)
    new_f1 = f1_score(y_test, new_model.predict(X_test), average="macro")
    new_acc = accuracy_score(y_test, new_model.predict(X_test))

    model_path = f"models/{target}_model.joblib"

    # Purane model ko isi test set par evaluate karo (fair comparison)
    old_f1 = None
    if os.path.exists(model_path):
        old_model = joblib.load(model_path)
        old_f1 = f1_score(y_test, old_model.predict(X_test), average="macro")

    with mlflow.start_run(run_name=f"retrain-{target}"):
        mlflow.log_param("target", target)
        mlflow.log_param("algorithm", "LogisticRegression")
        mlflow.log_param("total_rows", len(data))
        mlflow.log_param("verified_complaints_used", n_verified)
        mlflow.log_metric("new_accuracy", new_acc)
        mlflow.log_metric("new_f1_macro", new_f1)
        if old_f1 is not None:
            mlflow.log_metric("old_f1_macro", old_f1)

        promote = old_f1 is None or new_f1 >= old_f1
        mlflow.log_param("promoted", promote)

    if promote:
        if os.path.exists(model_path):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy(model_path, f"models/archive/{target}_model_{stamp}.joblib")
        joblib.dump(new_model, model_path)
        status = "PROMOTED (naya model live)"
    else:
        status = "REJECTED (purana model hi rakha)"

    print(f"[{target}] old_f1={old_f1}, new_f1={new_f1:.3f} -> {status}")
    return {"old_f1": old_f1, "new_f1": new_f1, "promoted": promote}


def run_retraining():
    init_db()
    data, n_verified = load_training_data()
    print(f"Training rows: {len(data)} (verified complaints: {n_verified})")

    results = {}
    for target in ["category", "priority"]:
        results[target] = retrain_target(target, data, n_verified)

    info = {
        "retrained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "verified_used": n_verified,
        "results": results,
    }
    with open("models/retrain_info.json", "w") as f:
        json.dump(info, f, indent=2, default=str)
    return info


if __name__ == "__main__":
    run_retraining()
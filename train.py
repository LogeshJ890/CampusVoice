import json
import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

# MLflow ka data mlflow.db (SQLite) me save hoga
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CampusVoice")

df = pd.read_csv("data/complaints.csv")


def get_candidates():
    return {
        "LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, C=5.0)),
        ]),
        "NaiveBayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
    }


def train_target(target):
    X = df["complaint_text"]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    best = {"f1": -1, "name": None, "model": None, "acc": 0}

    for name, model in get_candidates().items():
        with mlflow.start_run(run_name=f"{target}-{name}"):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average="macro")

            # Params + metrics MLflow me log
            mlflow.log_param("target", target)
            mlflow.log_param("algorithm", name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_macro", f1)

            # Classification report ko file bana ke log karo
            report = classification_report(y_test, preds)
            report_path = f"models/report_{target}_{name}.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)
            mlflow.log_artifact(report_path)

            print(f"[{target}] {name}: accuracy={acc:.3f}, f1_macro={f1:.3f}")

            if f1 > best["f1"]:
                best = {"f1": f1, "name": name, "model": model, "acc": acc}

    # Best model ko Joblib se save karo
    path = f"models/{target}_model.joblib"
    joblib.dump(best["model"], path)
    print(f"==> Best for {target}: {best['name']} (f1={best['f1']:.3f}) saved at {path}\n")

    return {"algorithm": best["name"], "accuracy": best["acc"], "f1_macro": best["f1"]}


if __name__ == "__main__":
    summary = {}
    for target in ["category", "priority"]:
        summary[target] = train_target(target)

    with open("models/model_info.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Training complete! Summary:", summary)
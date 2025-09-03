# sentiment/src/train.py
import os, sys, argparse, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, accuracy_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/training.1600000.processed.noemoticon.csv")
    parser.add_argument("--sample", type=int, default=120000, help="сколько строк взять для ускорения")
    parser.add_argument("--output", default="model/model.pkl")
    parser.add_argument("--label_col", default=0)   # для Sentiment140
    parser.add_argument("--text_col", default=5)    # для Sentiment140
    args = parser.parse_args()

    # файл без заголовков
    df = pd.read_csv(args.input, header=None, encoding_errors="ignore")
    # сэмплируем для скорости
    if args.sample and len(df) > args.sample:
        df = df.sample(n=args.sample, random_state=42)

    y = df[args.label_col].replace({4:1, "4":1, 0:0, "0":0}).astype(int)
    X = df[args.text_col].astype(str)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    pipe.fit(X_tr, y_tr)
    y_prob = pipe.predict_proba(X_te)[:,1]
    y_hat = (y_prob >= 0.5).astype(int)

    print(f"ROC-AUC: {roc_auc_score(y_te, y_prob):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_te, y_prob):.4f}")
    print(f"F1:      {f1_score(y_te, y_hat):.4f}")
    print(f"Prec:    {precision_score(y_te, y_hat):.4f}")
    print(f"Recall:  {recall_score(y_te, y_hat):.4f}")
    print(f"Acc:     {accuracy_score(y_te, y_hat):.4f}")

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipe, args.output)
    print("Saved:", args.output)

if __name__ == "__main__":
    main()
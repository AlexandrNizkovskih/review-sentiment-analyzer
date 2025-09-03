# sentiment/src/infer.py
import os, sys, argparse, joblib, pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model/model.pkl")
    parser.add_argument("--input", required=True, help="CSV с текстами: либо одна колонка, либо укажи --text_col")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--text_col", default=None, help="имя/индекс колонки с текстом (по умолчанию единственная колонка 0)")
    parser.add_argument("--has_header", action="store_true")
    args = parser.parse_args()

    pipe = joblib.load(args.model)
    if args.has_header:
        df = pd.read_csv(args.input)
    else:
        df = pd.read_csv(args.input, header=None, encoding_errors="ignore")

    if args.text_col is None:
        # если одна колонка — берём её
        if df.shape[1] == 1:
            X = df.iloc[:,0].astype(str)
        else:
            # по умолчанию берём последнюю
            X = df.iloc[:,-1].astype(str)
    else:
        X = df[args.text_col].astype(str)

    proba = pipe.predict_proba(X)[:,1]
    pd.DataFrame({"proba": proba}).to_csv(args.output, index=False)
    print("Saved:", args.output)

if __name__ == "__main__":
    main()
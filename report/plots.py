import os, joblib, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score, \
    f1_score, precision_score, recall_score, accuracy_score
import yaml

# конфиг + пути
CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config.yaml"), "r", encoding="utf-8"))
MODEL_PATH = CFG.get("model_path", "model/model.pkl")
DATA_PATH = os.getenv("DATA_PATH", os.path.join("data","training.1600000.processed.noemoticon.csv"))
LABEL_COL = int(os.getenv("LABEL_COL", 0))   # 0 = label (0/4)
TEXT_COL  = int(os.getenv("TEXT_COL", 5))    # 5 = text
SAMPLE    = int(os.getenv("SAMPLE", 120000)) # чтобы быстро считать

# загрузка
df = pd.read_csv(DATA_PATH, header=None, encoding_errors="ignore")
if SAMPLE and len(df) > SAMPLE:
    df = df.sample(n=SAMPLE, random_state=42)

y = df[LABEL_COL].replace({4:1, "4":1, 0:0, "0":0}).astype(int)
X = df[TEXT_COL].astype(str)

# модель
pipe = joblib.load(MODEL_PATH)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
proba = pipe.predict_proba(X_te)[:,1] if hasattr(pipe,"predict_proba") else pipe.decision_function(X_te)

# метрики
fpr, tpr, _ = roc_curve(y_te, proba)
prec, rec, _ = precision_recall_curve(y_te, proba)
roc_auc = auc(fpr, tpr)
pr_auc  = average_precision_score(y_te, proba)
y_hat   = (proba >= 0.5).astype(int)
f1  = f1_score(y_te, y_hat)
p   = precision_score(y_te, y_hat)
r   = recall_score(y_te, y_hat)
acc = accuracy_score(y_te, y_hat)

# графики
os.makedirs("report", exist_ok=True)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],"--")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC (AUC={roc_auc:.3f})")
plt.savefig("report/roc_curve.png", dpi=150); plt.close()

plt.figure()
plt.plot(rec, prec)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR (AP={pr_auc:.3f})")
plt.savefig("report/pr_curve.png", dpi=150); plt.close()

plt.figure()
plt.hist(proba, bins=50)
plt.xlabel("proba"); plt.ylabel("count"); plt.title("Predicted probabilities")
plt.savefig("report/prob_hist.png", dpi=150); plt.close()

with open("report/metrics.md","w",encoding="utf-8") as f:
    f.write("# Отчёт по качеству\n\n")
    f.write("## Итоги\n")
    f.write(f"- ROC-AUC: {roc_auc:.4f}\n")
    f.write(f"- PR-AUC:  {pr_auc:.4f}\n")
    f.write(f"- F1:      {f1:.4f} (порог = 0.5)\n")
    f.write(f"- Precision / Recall: {p:.4f} / {r:.4f}\n")
    f.write(f"- Accuracy: {acc:.4f}\n\n")
    f.write("## Графики\n")
    f.write("- roc_curve.png — ROC-кривая\n")
    f.write("- pr_curve.png  — PR-кривая\n")
    f.write("- prob_hist.png — гистограмма вероятностей\n")

print("Готово: report/roc_curve.png, report/pr_curve.png, report/prob_hist.png и report/metrics.md")
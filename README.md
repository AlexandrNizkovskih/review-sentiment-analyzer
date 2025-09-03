# Review Sentiment Analyzer

Модель бинарной классификации отзывов (позитив/негатив).  
Сервис реализован как API (FastAPI) и CLI для пакетной обработки CSV.  
Есть отчёты с метриками и графиками.

![ROC Curve](report/roc_curve.png)
![PR Curve](report/pr_curve.png)

---

## Цель проекта
Автоматизировать анализ отзывов клиентов для отдела поддержки и маркетинга:  
- Быстро выявлять негативные отзывы.  
- Оценивать динамику удовлетворённости пользователей.  
- Поддерживать отчётность по каналам (email, соцсети).

---

## Решение
- Предобработка: очистка текста, токенизация, Bag-of-Words/TF-IDF.  
- Модель: Logistic Regression (сбалансированные классы).  
- Балансировка классов: undersampling/oversampling.  
- Интерфейсы: API (`/predict_one`, `/predict_csv`) и CLI.  
- Конфиг: `config.yaml`.  

---

## Метрики (снимок)
| Метрика   | Значение |
|-----------|----------|
| ROC-AUC   | 0.876 |
| PR-AUC    | 0.877 |
| F1-score  | 0.797 |
| Recall    | 0.800 |
| Precision | 0.794 |
| Accuracy  | 0.796 |

Интерпретация: модель уверенно отделяет позитивные и негативные отзывы.

---

## Быстрый старт

```
python -m venv .venv
.\.venv\Scripts ctivate
pip install -r requirements.txt
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
```

Swagger UI: http://127.0.0.1:8000/docs  
Healthcheck: http://127.0.0.1:8000/health  

Docker:
```
docker build -t review-sentiment .
docker run -p 8000:8000 review-sentiment
```

---

## Использование

Обучение:
```
python src/train.py --input data/training.csv --output model/model.pkl --sample 100000
```

CLI:
```
python src/predict.py --config config.yaml --input data/new_reviews.csv --output predictions.csv
```

API-запрос:
```
curl -X POST "http://127.0.0.1:8000/predict_one" -H "Content-Type: application/json" -d "{\"features\":{\"text\":\"The product works great!\"}}"
```

---

## Конфиг (config.yaml)
```
title: "Review Sentiment Analyzer"
model_path: "model/model.pkl"
target_col: "sentiment"
text_col: "text"
sample: 100000
```

---

## Отчёты
```
python report/plots.py
python report/thresholds.py
```
Результаты:  
- report/metrics.md  
- report/roc_curve.png, report/pr_curve.png, report/prob_hist.png  
- report/thresholds.csv, report/precision_at_k.txt  

---

## Структура
```
review_sentiment/
 ├── src/
 │   ├── train.py
 │   ├── predict.py
 │   └── app.py
 ├── report/
 ├── schemas/
 ├── config.yaml
 ├── DATA_PRIVACY.md
 ├── MODEL_CARD.md
 ├── requirements.txt
 └── README.md
```

---

## Приватность данных
Данные клиента (отзывы) не публикуются. В репозитории только код и отчёты.  
Для интеграции используйте свои данные, соблюдая config.yaml.
# Review Sentiment Classification Service

## 🎯 Цель проекта
Автоклассификация отзывов пользователей на позитив/негатив для ускорения обработки обращений и мониторинга NPS.

---

## 🛠️ Решение
- TF-IDF (1–2-граммы, 50k признаков)
- Классификатор: **Logistic Regression** (class_weight='balanced')
- Интерфейсы: **API** и **CLI**, порог в config.yaml (можно задать нейтральную зону)

---

##  Метрики качества
| Метрика   | Значение |
|-----------|----------|
| ROC-AUC   | 0.876 |
| PR-AUC    | 0.877 |
| F1        | 0.797 |
| Accuracy  | 0.796 |

---

##  Использование
~~~bash
python src/train.py --input data/training.1600000.processed.noemoticon.csv --sample 120000 --output model/model.pkl
python predict.py --input new_texts.csv --config config.yaml --output predictions.csv
~~~

## 🧩 Конфигурация (config.yaml)
~~~yaml
title: "Review Sentiment"
model_path: "model/model.pkl"
text_col: "text"
threshold: 0.5
~~~

##  Структура
review_sentiment/
 data/
 model/
 src/
 config.yaml
 report/
 README.md

##  Результат для заказчика
- Быстрое ранжирование отзывов
- Простая интеграция и настройка порога
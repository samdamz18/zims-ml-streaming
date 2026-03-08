# 🏦 ZIMS ML Streaming Pipeline
### Charge Code Classification at Scale — 128M Records · 12 Classes · 79,988:1 Imbalance Ratio

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Accuracy-99.91%25-2ea44f?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Macro_F1-0.9336-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Scale-128M_Records-8A2BE2?style=for-the-badge"/>
</p>

<p align="center">
  <a href="https://medium.com/@ojo.samuel.adedamola/classifying-128-million-financial-transactions-63ba864c0c9e">📖 Read the full write-up on Medium</a>
</p>

---

<p align="center">
  <img src="images/medium_preview.png" width="1080" alt="ZIMS ML Image Preview"/>
</p>

---

## 🗺️ Pipeline Architecture

<p align="center">
  <img src="images/pipeline_architecture.png" width="600" alt="ZIMS ML Streaming Pipeline Architecture"/>
</p>

---

## 📌 Overview

A **production-grade, streaming text classification pipeline** that automatically assigns financial transaction descriptions to charge codes — including rare codes that appear in as little as **0.001% of records**.

The core challenge: a **79,988:1 class imbalance** across 128 million records, where simply ignoring rare classes produces misleadingly high accuracy. This pipeline solves that with a multi-strategy approach to imbalance handling, memory-efficient streaming, and Macro F1 as the true model selection criterion.

```
Raw transaction description  →  Predicted charge code  →  Auto-apply or human review
"SPECIMEN COLLECTION FEE"    →  CSC (conf: 0.998)      →  ✅ Auto-applied
"RARE SPECIALIST CHARGE"     →  ILC (conf: 0.812)      →  👁 Flagged for review
```

---

## 🏆 Key Results

| Metric | Score |
|---|---|
| **Accuracy** | 99.91% |
| **Weighted F1** | 0.9991 |
| **Macro F1** ⭐ *(true measure)* | **0.9336** |
| **Throughput** | 2.8M predictions/sec |
| **Rare class min F1** | 0.766 (RTE) |
| **Training time** | 757s (Naive Bayes) |
| **Validation set size** | 25,689,281 records |

### Rare Class Performance (the hard part)

| Class | Training Samples | % of Dataset | F1 Score | Avg Confidence |
|---|---|---|---|---|
| ILC | 3,193 | 0.0025% | 0.7958 | 0.885 |
| MAE | 18,814 | 0.0146% | 0.9999 | 0.460 |
| GAF | 4,254 | 0.0033% | 0.8703 | 0.979 |
| RTE | 1,305 | 0.0010% | 0.7667 | 0.849 |
| OVC | 2,673 | 0.0021% | 0.9112 | 0.875 |
| POC | 37,479 | 0.0292% | 1.0000 | 1.000 |

> **Every single rare class exceeds F1 = 0.76** — despite some having fewer than 1,500 training examples out of 128 million records.

---

## 📊 Results Charts

<p align="center">
  <img src="images/model_comparison.png" width="700" alt="Model Comparison"/>
  <br/><em>Model comparison — Naive Bayes wins decisively on Macro F1 and trains 8× faster</em>
</p>

<p align="center">
  <img src="images/rare_class_f1.png" width="650" alt="Rare Class F1 by Model"/>
  <br/><em>F1-Score by model for all rare classes — NaiveBayes clears the 0.5 threshold on every class</em>
</p>

<p align="center">
  <img src="images/confusion_matrix.png" width="600" alt="Confusion Matrix"/>
  <br/><em>Confusion matrix on 25.6M validation records — near-perfect diagonal concentration</em>
</p>

<p align="center">
  <img src="images/confidence_analysis.png" width="700" alt="Confidence Analysis"/>
  <br/><em>Confidence score distribution and per-class confidence breakdown</em>
</p>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│              Raw Transaction Data                │
│     128M training records + 24.8M staging       │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
              ┌────────────────┐
              │  Label Mapper  │  map_label() → 12 charge classes
              └───────┬────────┘
                      │
                      ▼
          ┌───────────────────────┐
          │   Imbalance Analysis  │  79,988:1 ratio · 6 severely rare classes
          └──────┬─────────┬──────┘
                 │         │
         ┌───────┘         └───────┐
         ▼                         ▼
  Custom Class Weights      Stratified Split
  (Rare ×20–50 boost)       (stratify=y, 80/20)
         └───────┐   ┌───────┘
                 ▼   ▼
        ┌──────────────────────┐
        │   HashingVectorizer  │  n-grams(1,3) · 2M features · 100% sparse
        └──────────┬───────────┘
                   │
         ┌─────────┼─────────┐
         ▼         ▼         ▼
     SGD Bal   SGD Cust   NaiveBayes ⭐
     F1:0.816  F1:0.474   F1:0.934
         └─────────┼─────────┘
                   │  Select by Macro F1
                   ▼
        ┌──────────────────────┐
        │  MetricsTracker +    │  Per-class F1 · Confidence · Drift
        │     Monitoring       │
        └──────────┬───────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
   conf ≥ 0.95           conf < 0.95
   (≥ 0.80 rare)         or rare class
         │                   │
         ▼                   ▼
   Auto-Apply          Human Review ──► Incremental Learning
                                        model.partial_fit()
                                              │
                                              └──────────► (back to training)
```

---

## ⚠️ The Key Insight: Why Weighted F1 Will Mislead You

This is the most important lesson from this project.

```python
# SGD with Custom Weights — looks great on the wrong metric:
Weighted F1 : 0.9977   # ← dominated by NIC (81% of data)
Macro F1    : 0.4739   # ← the truth: catastrophic rare class failure
GAF F1      : 0.0000   # ← complete miss
ILC F1      : 0.0000   # ← complete miss

# Naive Bayes — the honest picture:
Weighted F1 : 0.9991   # ← similarly high
Macro F1    : 0.9336   # ← and actually works for rare classes
GAF F1      : 0.8703   # ← strong
ILC F1      : 0.7958   # ← strong
```

**Always select models on Macro F1 for imbalanced classification problems.**

---

## 🧰 Tech Stack

- **Python 3.8+**
- **scikit-learn** — HashingVectorizer, SGDClassifier, MultinomialNB, StratifiedKFold
- **imbalanced-learn** — SMOTE (optional, for augmentation)
- **pandas / NumPy** — data processing
- **matplotlib / seaborn** — visualisation
- **joblib** — model serialisation

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install scikit-learn imbalanced-learn pandas numpy matplotlib seaborn joblib
```

### Directory Structure

```
ZIMS-ML-STREAMING/
├── datasets/
│   ├── zims_training_dataset.csv       # 128M labelled records
│   └── zims_staging_hist_dataset.csv   # 24.8M unlabelled records
├── models/
│   ├── zims_fee_model.pkl              # Trained Naive Bayes model
│   └── vectorizer.pkl                  # HashingVectorizer
├── output/
│   ├── zims_auto_apply.csv             # High-confidence predictions
│   ├── zims_for_review.csv             # Flagged for human review
│   ├── all_cases_predicted.csv         # All predictions
│   ├── model_metadata.json             # Config + metrics
│   ├── monitoring_report.json          # Monitoring statistics
│   └── rare_class_performance.json     # Rare class breakdown
└── charge_classification_improved_pipeline.ipynb
```

### Running the Pipeline

```python
# 1. Configure paths in the notebook
BASE_DIR = "path/to/your/project"

# 2. Run all cells — the pipeline will:
#    - Load and analyse class distribution
#    - Compute custom class weights
#    - Vectorise with HashingVectorizer
#    - Train SGD (balanced), SGD (custom weights), Naive Bayes
#    - Select best model by Macro F1
#    - Generate predictions with confidence scores
#    - Route to auto-apply vs review queues
#    - Save monitoring report
```

### Incremental Learning (continuous improvement)

```python
# Feed verified human corrections back to the model
new_features = vectorizer.transform(verified_descriptions)
model.partial_fit(new_features, verified_labels, classes=all_classes)

# Rare class F1 improves with every verified correction
```

---

## 📊 Model Comparison

| Model | Accuracy | Weighted F1 | Macro F1 ⭐ | Train Time |
|---|---|---|---|---|
| SGD Logistic (Balanced) | 99.83% | 0.9984 | 0.8158 | 6,016s |
| SGD Logistic (Custom Weights) | 99.80% | 0.9977 | 0.4739 | 5,492s |
| **Naive Bayes (Winner)** | **99.91%** | **0.9991** | **0.9336** | **757s** |

Naive Bayes wins on every meaningful metric *and* trains 8× faster — a strong reminder that simpler models often outperform complex ones at extreme scale.

---

## 🔑 Design Decisions

**Why HashingVectorizer?**
Building a TF-IDF vocabulary over 128M records is not feasible in memory. HashingVectorizer hashes n-grams to a fixed 2M-dimension sparse space at transform time — zero vocabulary storage required.

**Why Macro F1 for model selection?**
Weighted F1 is dominated by NIC (81% of data). A model can score 0.998 Weighted F1 while completely failing rare classes. Macro F1 averages equally across all 12 classes regardless of frequency.

**Why class-aware confidence thresholds?**
A single threshold calibrated on overall confidence systematically rejects rare-class predictions (which the model is inherently less certain about). Stratified thresholds (0.95 for common, 0.80 for rare) handle this correctly.

**Why Naive Bayes over SGD?**
At low alpha (0.1), Naive Bayes produces strong likelihood estimates for rare diagnostic tokens. SGD with class weights struggles to shift decision boundaries sufficiently for classes appearing in <0.001% of training data.

---

## 📈 Monitoring

The pipeline generates a full monitoring report after each prediction run:

```json
{
  "confidence_stats": {
    "mean": 0.9481,
    "median": 1.0000,
    "std": 0.0738
  },
  "rare_class_stats": {
    "POC": { "count": 8210, "avg_confidence": 1.000 },
    "ILC": { "count": 282,  "avg_confidence": 0.885 },
    "MAE": { "count": 1,    "avg_confidence": 0.460 }
  }
}
```

Low confidence on a rare class (like MAE at 0.460) flags it for human review automatically — the system knows what it doesn't know.

---

## 📄 License

MIT License — see `LICENSE` for details.

---

## ✍️ Author

**Samuel Ojo**
**#codewithsam**
Data Scientist · [LinkedIn](https://www.linkedin.com/in/samuel-adedamola-ojo/) · [Medium](https://medium.com/@ojo.samuel.adedamola/classifying-128-million-financial-transactions-63ba864c0c9e)

*If this project helped you, a ⭐ on GitHub goes a long way!*

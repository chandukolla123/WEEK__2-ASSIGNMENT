# 💳 Credit Approval Prediction using Logistic Regression

### Week 2 Assignment — Binary Classification with Logistic Regression   
**Toolchain:** Python • VS Code • GitHub • scikit-learn • Matplotlib  

---

## 🎯 Objective

Develop a **binary classification model** using **Logistic Regression** to predict whether a loan or credit application should be approved based on applicant financial and demographic features.

This project simulates a **Fintech credit scoring workflow**, including data preprocessing, model training, interpretation, and evaluation.

---

## 🧾 Dataset

**Source:** [Credit Risk Dataset — Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)  
**File:** `data/credit_risk_dataset.csv`  
**Size:** ~32,581 rows × 12 columns

| Column | Description | Type |
|---------|--------------|------|
| `person_age` | Applicant’s age | Numeric |
| `person_income` | Annual income | Numeric |
| `person_home_ownership` | Home ownership status (RENT / OWN / MORTGAGE) | Categorical |
| `person_emp_length` | Employment length in years | Numeric |
| `loan_intent` | Loan purpose (EDUCATION / MEDICAL / PERSONAL / etc.) | Categorical |
| `loan_grade` | Assigned loan grade (A–G) | Categorical |
| `loan_amnt` | Loan amount | Numeric |
| `loan_int_rate` | Loan interest rate (%) | Numeric |
| `loan_status` | **Target variable** — 1 = Approved / Paid, 0 = Defaulted | **Target** |
| `loan_percent_income` | Loan amount as % of income | Numeric |
| `cb_person_default_on_file` | Whether applicant had previous default | Categorical |
| `cb_person_cred_hist_length` | Credit history length | Numeric |

---

## ⚙️ Project Structure

credit_approval_logreg_project/
│
├── data/
│ └── credit_risk_dataset.csv
│
├── src/
│ └── main.py
│
├── outputs/
│ ├── eda/
│ ├── evaluation/
│ ├── interpretation/
│ └── model_pipeline.joblib
│
├── requirements.txt
├── README.md
└── .gitignore


---

## 🧠 Methodology

### 1️⃣ Data Exploration (EDA)
- Visualized class balance (`loan_status`)
- Histograms and boxplots for numeric features
- Checked missing values and outliers
- Categorical feature frequency plots

### 2️⃣ Preprocessing Pipeline
Implemented via **`ColumnTransformer` + `Pipeline`** in scikit-learn:
- **Numeric columns:** median imputation + `StandardScaler`
- **Categorical columns:** most frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
- **Train/test split:** 80/20 with stratification on target
- **Random seed:** 42 (for reproducibility)

### 3️⃣ Model
- **Algorithm:** Logistic Regression (`solver="liblinear"`, `class_weight="balanced"`)
- **Regularization (C):** 1.0  
- **Evaluation metrics:** Accuracy, Precision, Recall, F1, ROC-AUC

### 4️⃣ Interpretation
Computed coefficients and **odds ratios** (`exp(coef_)`) to understand feature impact.

---

## 📈 Model Performance

| Metric | Score |
|---------|-------:|
| **Accuracy** | 0.814 |
| **Precision** | 0.552 |
| **Recall** | 0.780 |
| **F1-score** | 0.646 |
| **ROC-AUC** | 0.871 |

---

## 🔍 Key Insights

| Feature | Odds Ratio | Interpretation |
|:--------------------------------|:-----------:|:----------------------------------------------|
| `loan_grade_G` | 15.11 | Grade G strongly increases approval odds (model encoding effect) |
| `loan_percent_income` | 3.92 | Higher loan-to-income ratio increases approval odds (inverse trend — check normalization) |
| `loan_grade_A` | 0.14 | Grade A loans have lower approval odds (likely encoding inversion) |
| `loan_amnt` | 0.52 | Larger loans are less likely to be approved |
| `person_income` | 1.03 | Higher income slightly improves approval odds |
| `loan_int_rate` | 1.23 | Higher rates correlate with approvals (risk-based pricing) |
| `person_age` | 0.98 | Older applicants slightly less likely to be approved |
| `cb_person_cred_hist_length` | 1.01 | Longer credit history improves approval chance |

---

## 📊 Threshold Optimization

A threshold sweep (0.01–0.99) was performed to analyze the **precision–recall trade-off**:

| Threshold | Precision | Recall | Interpretation |
|------------|------------|---------|----------------|
| 0.30 | 0.40 | 0.87 | More approvals, higher risk |
| **0.50** | **0.55** | **0.78** | **Balanced performance** (default) |
| 0.60 | 0.63 | 0.72 | Safer approvals, lower volume |
| 0.70 | 0.70 | 0.64 | Conservative policy |

**Recommended threshold:** `0.55`  
→ Provides a good trade-off for a fintech aiming to grow approvals while controlling default risk.

---

## 🗂️ Outputs Generated

After running `main.py`, results are automatically saved in `outputs/`:

outputs/
├── eda/
│ ├── class_balance.png
│ ├── numeric_histograms.png
│ └── missing_values_summary.csv
│
├── evaluation/
│ ├── confusion_matrix.png
│ ├── roc_curve.png
│ ├── precision_recall_curve.png
│ ├── threshold_analysis.csv
│ └── test_metrics.json
│
├── interpretation/
│ └── feature_coefficients_odds.csv
│
└── model_pipeline.joblib


---

## ▶️ How to Run

### **1️⃣ Create virtual environment**

python -m venv .venv
.venv\Scripts\activate

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Run the pipeline
python src/main.py


All results will be saved automatically under outputs/.
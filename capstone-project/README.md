# capstone-project
Capstone Project

# Setup
- conda env create -f environment.yml
- conda activate capstone-project

# Update
- conda env update -f environment.yml



# Personal Finance Advisor – Capstone Project

This repository contains a complete pipeline for building and deploying a **personal AI financial advisor**. It includes exploratory data analysis, regression, classification, clustering, dynamic budgeting utilities, and a Streamlit app for interactive financial advice. Use this README as a single, end‑to‑end guide.

---

## 📦 What You Get

- **Six Jupyter notebooks** that build the pipeline step‑by‑step
- **Training script** that exports all required models (`.pkl`)
- **Advisor layer** that loads models, parses inputs, assigns personas, and generates advice
- **Budget utilities** that compare against the 50/30/20 rule and dynamically reallocate Wants → Savings (optional)
- **Streamlit app** to interact with the advisor using natural language

---

## 📂 Project Structure

```
.
├── 01_data_exploration.ipynb                         # Exploratory Data Analysis
├── 02_regression_model.ipynb                         # Regression (predict savings)
├── 03_regression_insights.ipynb                      # Regression interpretation & insights
├── 04_classification_models.ipynb                    # Classifiers (goal met, stress level)
├── 05_clustering_models.ipynb                        # Clustering -> Personas
├── 06_budget_analysis_and_recommendations.ipynb      # Budget rule analysis & recommendations
├── train_financial_models.py                         # Train & save models under ../models/
├── llm_layer.py                                      # Loads models + persona mapping + advice
├── budget_utils.py                                   # Budget rule utilities (50/30/20 + reallocation)
├── streamlit_app.py                                  # Streamlit front-end
└── __pycache__/                                      # Python cache (ignore)
```

> **Model paths:** `llm_layer.py` expects `.pkl` files under `../models/` (one directory above this folder). `train_financial_models.py` writes to the same location by default. Adjust paths if your layout differs.

---

## ⚙️ Prerequisites

- Python 3.12+ ( Do not use 3.13+ , had issues compiling the packages)
- pip
- (Optional) Virtual environment tooling (`venv` or `conda`)

Recommended packages (install via `requirements.txt`): `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`, `matplotlib`, `seaborn`, `streamlit`.

---

## 🚀 Quick Start (Copy/Paste)

```bash
# 1) Clone and enter the repo
git clone capstone-project
cd capstone-project

# 2) Create and activate a virtual environment
python3 -m venv venv
# Mac/Linux
source venv/bin/activate
# Windows (PowerShell)
# venv\Scripts\Activate.ps1

# 3) Install dependencies
pip install -r requirements.txt

# 4) (Optional) Run notebooks in order to validate pipeline
#    01 -> 02 -> 03 -> 04 -> 05 -> 06

# 5) Train and export models to ../models/
python train_financial_models.py

# 6) Launch the Streamlit app
streamlit run streamlit_app.py
```

---

## 📒 Notebook Workflow (Run in Order)

1. **01_data_exploration.ipynb** – Explore and clean the dataset.  
2. **02_regression_model.ipynb** – Train regression model for savings prediction.  
3. **03_regression_insights.ipynb** – Interpret the regression and feature impacts.  
4. **04_classification_models.ipynb** – Train classifiers (savings goal met, stress level).  
5. **05_clustering_models.ipynb** – Build clustering model; map clusters → personas.  
6. **06_budget_analysis_and_recommendations.ipynb** – Evaluate budget vs. 50/30/20 and generate recommendations.

> You can run the Streamlit app without re‑running all notebooks as long as you have valid trained models in `../models/`.

---

## 🧠 Advisor Layer (`llm_layer.py`)

The `AdvisorLLM` class:
- Loads trained regression, classification, and clustering models
- Parses natural language input (e.g., “I make 70000 and spend 20000”)
- Predicts savings, goal probability, and stress level
- Assigns a financial persona via clustering
- Computes budget vs. the 50/30/20 rule using `budget_utils.compare_to_50_30_20`
- Optionally rebalances Wants → Savings using `budget_utils.reallocate_wants`
- Returns a structured JSON with results, advice, and snippets (with `text`, `title`, `source`, `chunk` keys)

**Minimal example:**

```python
from llm_layer import AdvisorLLM

advisor = AdvisorLLM()
result = advisor.answer("I make 70000 and spend 20000")
print(result)
```

**Typical output (example):**
```json
{
  "result": {
    "Pred_Savings_XGB": 322.1,
    "Cluster": 1,
    "Persona": "Debt-Heavy Subscribers",
    "Goal_Prob": 1.0,
    "Goal_Label": 0,
    "Stress_Level": "Medium",
    "Budget_Rule": {
      "rule": {"Needs_pct": 50.0, "Wants_pct": 30.0, "Savings_pct": 20.0},
      "actual": {"Needs_pct": 19.1, "Wants_pct": 7.4, "Savings_pct": 73.5},
      "total_budget": 68000.0
    }
  },
  "advice": ["📉 Reduce subscriptions...", "⚖️ Your Needs spending is higher..."],
  "snippets": [
    {"text": "I make 70000 and spend 20000", "title": "User Query", "source": "llm_layer", "chunk": 0}
  ]
}
```

---

## 💻 Streamlit App (`streamlit_app.py`)

Run:
```bash
streamlit run streamlit_app.py
```

Features:
- Accepts natural language like *“I make 70,000 and spend 20,000”*
- Displays: predicted savings, goal probability, stress level, persona
- Compares budget vs. 50/30/20 rule
- Shows advice items
- Renders snippets with `text`, `title`, `source`, `chunk`

---

## 🧩 Budget Utilities (`budget_utils.py`)

- `compare_to_50_30_20(budget_df, amount_col="Amount", category_col="Category")`  
  - Flexible column detection: works with `Amount`/`Budget`/`Value` and `Category`/`Type`/`Label`  
  - Returns both styles of keys for backward compatibility:
    - `rule["Needs_pct"]`, `actual["Needs_pct"]`, etc.
    - `rule["Needs"]`, `actual["Needs"]` (same values as percentages)
- `reallocate_wants(budget_df, target_wants_pct=30.0, ...)`  
  - If Wants% > target, shifts the excess from Wants → Savings (returns a new DataFrame)

**Expected input format for budget checks:**
```python
budget_df = pd.DataFrame([
    {"Category": "Needs", "Amount": needs_amt},
    {"Category": "Wants", "Amount": wants_amt},
    {"Category": "Savings", "Amount": savings_amt},
])
```

---

## 🧰 Troubleshooting

- **KeyError: 'Needs_pct'**  
  Your UI expects legacy keys. The provided `compare_to_50_30_20` returns both `Needs_pct` and `Needs`, so ensure you’re importing the updated `budget_utils.py` and not a cached version. Clear `__pycache__/` if needed.

- **TypeError: string indices must be integers** (for snippets)  
  Ensure `llm_layer.answer()` returns `snippets` as a list of dicts with keys `text`, `title`, `source`, `chunk` (not raw strings).

- **KeyError: 'title'** (for snippets)  
  Same as above; snippets must include `title` and `source`. The updated `llm_layer.py` provides placeholders (`"User Query"`, `"llm_layer"`).

- **Model load errors**  
  Confirm trained `.pkl` files exist under `../models/`. If your project layout is different, edit paths in `llm_layer.py` and `train_financial_models.py` accordingly.

---

## 📝 Git Commands

```bash
git status                             # See what changed
git add llm_layer.py budget_utils.py   # Stage modified files
git commit -m "Update advisor layer and dynamic budgeting"
git push origin main                   # Push to your branch
```

---

## 🚫 Suggested .gitignore

> Add a separate `.gitignore` file to your repo using the content below.

```
# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd

# Jupyter
.ipynb_checkpoints/

# Virtual environment
venv/
.env/

# Models and artifacts
*.pkl
*.joblib
models/

# Streamlit
.streamlit/

# OS files
.DS_Store
Thumbs.db
```

---

## ✅ Notes

- Train models before running the app; otherwise `llm_layer.py` cannot load them.  
- Budget percentages are computed dynamically from totals; optional reallocation can shift Wants → Savings to meet targets.  
- Keep large or sensitive artifacts (like `.pkl` models) out of version control.

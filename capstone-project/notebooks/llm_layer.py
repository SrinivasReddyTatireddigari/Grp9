# llm_layer.py
import re
import joblib
import pandas as pd
from budget_utils import compare_to_50_30_20, reallocate_wants

class AdvisorLLM:
    def __init__(self):
        # Load models
        self.reg_actual = joblib.load("../models/actual_savings_reg.pkl")
        self.reg_actual_cols = joblib.load("../models/actual_savings_columns.pkl")

        self.clf_goal = joblib.load("../models/savings_goal_met_clf.pkl")
        self.clf_goal_cols = joblib.load("../models/savings_goal_met_columns.pkl")

        self.clf_stress = joblib.load("../models/financial_stress_level_clf.pkl")
        self.clf_stress_cols = joblib.load("../models/financial_stress_level_columns.pkl")

        self.scaler_trk = joblib.load("../models/tracker_scaler.pkl")
        self.kmeans_trk = joblib.load("../models/tracker_kmeans.pkl")

        self.cluster_features = [
            "monthly_income","monthly_expense_total","savings_rate","budget_goal",
            "credit_score","debt_to_income_ratio","loan_payment","investment_amount",
            "subscription_services","emergency_fund","transaction_count",
            "discretionary_spending","essential_spending","rent_or_mortgage",
            "financial_advice_score"
        ]

        self.persona_map = {
            0: "Stable Savers",
            1: "Debt-Heavy Subscribers",
            2: "Busy Balanced Spenders",
            3: "Financially Vulnerable",
            4: "Capable but Disengaged",
        }

        # persona-based recommended splits
        self.persona_splits = {
            "Stable Savers": {"needs": 0.5, "wants": 0.3, "savings": 0.2},
            "Debt-Heavy Subscribers": {"needs": 0.65, "wants": 0.25, "savings": 0.1},
            "Busy Balanced Spenders": {"needs": 0.55, "wants": 0.35, "savings": 0.1},
            "Financially Vulnerable": {"needs": 0.75, "wants": 0.2, "savings": 0.05},
            "Capable but Disengaged": {"needs": 0.6, "wants": 0.3, "savings": 0.1},
        }

    def _align(self, df, cols):
        return pd.get_dummies(df).reindex(columns=cols, fill_value=0)

    def _parse_text(self, text: str):
        nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text)]
        income = nums[0] if nums else 3500.0
        expense = nums[1] if len(nums) > 1 else 2800.0

        row = {
            "monthly_income": income,
            "monthly_expense_total": expense,
            "savings_rate": 0.20,
            "budget_goal": 3000,
            "credit_score": 700,
            "debt_to_income_ratio": 0.30,
            "loan_payment": 200,
            "investment_amount": 150,
            "subscription_services": 3,
            "emergency_fund": 500,
            "transaction_count": 70,
            "discretionary_spending": max(0.0, expense * 0.25),
            "essential_spending": max(0.0, expense * 0.75),
            "rent_or_mortgage": min(expense * 0.4, 1500),
            "financial_advice_score": 50,
            "financial_scenario": "inflation",
            "income_type": "Salary",
            "category": "Utilities",
            "cash_flow_status": "Positive",
            "financial_stress_level": "Low",
        }
        return row

    # NEW: always return [{"text": "..."}] so Streamlit code using s["text"] works
    def _make_snippets(self, query: str, k: int):
        # Prefer sentence-ish chunks; fall back to tokens if no punctuation
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", query) if s.strip()]
        if not sentences:
            sentences = [t for t in query.split() if t.strip()]
        snippets = []
        for i, s in enumerate(sentences[:max(0, int(k))]):
            snippets.append({
                "text": s,
                "title": "User Query",     # placeholder title
                "source": "llm_layer",     # placeholder source
                "chunk": i                 # index number
            })
        return snippets

    def _generate_advice(self, persona, stress_pred, budget_check):
        advice = []

        # Stress-based advice
        sp = str(stress_pred).lower()
        if sp in ["high", "very high"]:
            advice.append("⚠️ Your financial stress level is high. Focus on reducing debt and boosting your emergency fund.")
        elif sp == "medium":
            advice.append("😐 You show moderate financial stress. Keep expenses in check and grow savings gradually.")
        else:
            advice.append("✅ Low financial stress detected. Keep following your plan!")

        # Persona-based nudges
        if persona == "Debt-Heavy Subscribers":
            advice.append("📉 Reduce subscriptions and discretionary spending to free up cash for debt repayment.")
        elif persona == "Financially Vulnerable":
            advice.append("🚨 High essential spending detected. Consider renegotiating fixed costs and building a starter emergency fund.")
        elif persona == "Capable but Disengaged":
            advice.append("💡 You have capacity to save more. Automate investments to build wealth consistently.")
        elif persona == "Busy Balanced Spenders":
            advice.append("📊 Balance looks okay, but track wants carefully so they don’t creep up.")
        elif persona == "Stable Savers":
            advice.append("👏 Excellent balance! Consider diversifying investments.")

        # Budget check differences vs rule
        for k, v in budget_check["actual"].items():
            if not k.endswith("_pct"):  # skip duplicate keys from backward-compat
                rule_pct = budget_check["rule"].get(k, 0.0)
                if v > rule_pct * 1.2:
                    advice.append(f"⚖️ Your {k} spending is higher than the 50/30/20 rule. Try rebalancing.")

        return advice

    def answer(self, query: str, k_snippets: int = 3):
        try:
            row = self._parse_text(query)
            df = pd.DataFrame([row])

            # Prediction: savings regression
            X_actual = self._align(df.copy(), self.reg_actual_cols)
            actual_savings = float(self.reg_actual.predict(X_actual)[0])

            # Prediction: goal classifier
            X_goal = self._align(df.copy(), self.clf_goal_cols)
            goal_pred = int(self.clf_goal.predict(X_goal)[0])
            goal_prob = float(self.clf_goal.predict_proba(X_goal).max())

            # Prediction: stress classifier
            X_stress = self._align(df.copy(), self.clf_stress_cols)
            stress_pred = str(self.clf_stress.predict(X_stress)[0])

            # Clustering -> persona
            Xc = pd.DataFrame([{f: row.get(f, 0) for f in self.cluster_features}])
            Z = self.scaler_trk.transform(Xc)
            cluster_id = int(self.kmeans_trk.predict(Z)[0])
            persona = self.persona_map.get(cluster_id, f"Cluster {cluster_id}")

            # --- Budget Allocation ---
            income = row["monthly_income"]
            expense = row["monthly_expense_total"]

            split = self.persona_splits.get(persona, {"needs": 0.6, "wants": 0.3, "savings": 0.1})
            needs_amt = expense * split["needs"]
            wants_amt = expense * split["wants"]
            savings_amt = max(0.0, income - expense)

            budget_df = pd.DataFrame([
                {"Category": "Needs", "Amount": needs_amt},
                {"Category": "Wants", "Amount": wants_amt},
                {"Category": "Savings", "Amount": savings_amt},
            ])

            # Compare to 50/30/20 rule (backward-compatible keys included by our budget_utils)
            budget_check = compare_to_50_30_20(budget_df, amount_col="Amount")
            budget_check = {
                "rule": {k: float(v) for k, v in budget_check["rule"].items()},
                "actual": {k: float(v) for k, v in budget_check["actual"].items()},
                "total_budget": float(budget_check["total_budget"]),
            }

            # Advice generation
            advice = self._generate_advice(persona, stress_pred, budget_check)

            out = {
                "result": {
                    "Pred_Savings_XGB": round(actual_savings, 2),
                    "Cluster": cluster_id,
                    "Persona": persona,
                    "Goal_Prob": round(goal_prob, 3),
                    "Goal_Label": goal_pred,
                    "Stress_Level": stress_pred,
                    "Budget_Rule": budget_check,
                },
                "advice": advice,
                # FIX: snippets must be dicts with a "text" key
                "snippets": self._make_snippets(query, k_snippets),
            }
            return out
        except Exception as e:
            return {"error": str(e)}

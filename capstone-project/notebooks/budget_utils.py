# budget_utils.py
from __future__ import annotations
import pandas as pd
from typing import Dict

def _detect_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def compare_to_50_30_20(
    budget_df: pd.DataFrame,
    amount_col: str = "Amount",
    category_col: str = "Category",
) -> Dict[str, Dict[str, float]]:
    """
    Compare an input budget (Needs/Wants/Savings) against the 50/30/20 rule.

    Backward-compatible return structure:
      - rule: includes both 'Needs','Wants','Savings' and 'Needs_pct','Wants_pct','Savings_pct'
      - actual: includes both styles as well
      - total_budget: numeric sum of all amounts

    Column detection:
      - If amount_col/category_col not present, auto-detect from common names.
    """
    # Detect columns if not present
    if category_col not in budget_df.columns:
        detected = _detect_col(budget_df, ["Category", "category", "Type", "type", "Label", "label"])
        if detected is None:
            raise ValueError(
                "Category column not found. Provide `category_col` or rename one of: "
                "['Category','Type','Label']"
            )
        category_col = detected

    if amount_col not in budget_df.columns:
        detected = _detect_col(budget_df, ["Amount", "amount", "Budget", "budget", "Value", "value"])
        if detected is None:
            raise ValueError(
                "Amount column not found. Provide `amount_col` or rename one of: "
                "['Amount','Budget','Value']"
            )
        amount_col = detected

    df = budget_df[[category_col, amount_col]].copy()
    df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)

    # Sum by category and compute total
    sums = df.groupby(category_col, dropna=False)[amount_col].sum()
    total = float(sums.sum())

    # Rule (50/30/20)
    rule_needs = 50.0
    rule_wants = 30.0
    rule_savings = 20.0

    # Helper for actual %
    def pct(cat: str) -> float:
        if total <= 0:
            return 0.0
        return float(sums.get(cat, 0.0) / total * 100.0)

    actual_needs = pct("Needs")
    actual_wants = pct("Wants")
    actual_savings = pct("Savings")

    # Build backward-compatible dicts (both styles)
    rule = {
        "Needs": rule_needs,
        "Wants": rule_wants,
        "Savings": rule_savings,
        "Needs_pct": rule_needs,
        "Wants_pct": rule_wants,
        "Savings_pct": rule_savings,
    }
    actual = {
        "Needs": actual_needs,
        "Wants": actual_wants,
        "Savings": actual_savings,
        "Needs_pct": actual_needs,
        "Wants_pct": actual_wants,
        "Savings_pct": actual_savings,
    }

    return {"rule": rule, "actual": actual, "total_budget": total}


def reallocate_wants(
    budget_df: pd.DataFrame,
    target_wants_pct: float = 30.0,
    amount_col: str = "Amount",
    category_col: str = "Category",
) -> pd.DataFrame:
    """
    If Wants% > target, shift the excess from Wants to Savings.
    Non-destructive: returns a new DataFrame.
    """
    # Auto-detect columns if needed
    if category_col not in budget_df.columns:
        category_col = _detect_col(budget_df, ["Category", "category", "Type", "type", "Label", "label"]) or "Category"
    if amount_col not in budget_df.columns:
        amount_col = _detect_col(budget_df, ["Amount", "amount", "Budget", "budget", "Value", "value"]) or "Amount"

    df = budget_df.copy()
    if category_col not in df.columns or amount_col not in df.columns:
        raise ValueError("reallocate_wants: required columns not found.")

    # Ensure all three categories exist
    for cat in ["Needs", "Wants", "Savings"]:
        if not (df[category_col] == cat).any():
            df = pd.concat(
                [df, pd.DataFrame([{category_col: cat, amount_col: 0.0}])],
                ignore_index=True
            )

    # Recompute totals
    df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)
    total = float(df[amount_col].sum())
    if total <= 0:
        return df

    wants_mask = df[category_col] == "Wants"
    savings_mask = df[category_col] == "Savings"

    wants_amt = float(df.loc[wants_mask, amount_col].sum())
    current_wants_pct = wants_amt / total * 100.0

    if current_wants_pct <= target_wants_pct:
        return df

    # Shift excess from Wants to Savings
    excess_pct = current_wants_pct - target_wants_pct
    shift_amt = total * (excess_pct / 100.0)

    df.loc[wants_mask, amount_col] = df.loc[wants_mask, amount_col] - shift_amt
    df.loc[savings_mask, amount_col] = df.loc[savings_mask, amount_col] + shift_amt

    # Guard against tiny negatives due to float precision
    df[amount_col] = df[amount_col].clip(lower=0.0)

    return df

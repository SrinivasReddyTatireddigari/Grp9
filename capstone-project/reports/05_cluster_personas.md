# Financial Personas from Clustering (k=5)

## Cluster Profiles (Mean Values)

  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Cluster   Monthly   Monthly   Savings   Credit   Debt-to-Income   Loan      Investment   Subscriptions   Emergency   Transaction   Discretionary   Essential   Rent/Mortgage   Advice
            Income    Expense   Rate      Score                     Payment   Amount                       Fund        Count         Spending        Spending                    Score
  --------- --------- --------- --------- -------- ---------------- --------- ------------ --------------- ----------- ------------- --------------- ----------- --------------- --------
  0         4383.95   2839.73   0.30      681.44   0.29             505.43    340.95       4.84            988.56      41.13         494.61          2168.95     1219.57         60.04

  1         3950.71   2806.25   0.17      677.60   0.44             529.59    513.44       5.24            795.78      62.95         442.42          2058.06     992.16          67.31

  2         4051.54   3303.96   0.23      673.13   0.32             481.76    342.76       5.12            1140.37     76.43         479.70          2440.19     1427.57         70.69

  3         3433.72   3273.49   0.17      680.41   0.33             492.73    458.50       5.28            950.13      42.63         541.62          2311.88     1306.03         31.29

  4         4198.50   2807.70   0.25      686.54   0.38             536.15    362.99       4.45            1123.01     75.46         536.05          2078.76     1084.47         24.24
  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## Cluster 0 – **Stable but Advice-Heavy**
- **Income**: ~4384  
- **Expenses**: ~2839  
- **Savings Rate**: ~30%  
- **Credit Score**: ~681  
- **Behavior**: Good balance between income and expenses, moderate discretionary spending, relies heavily on financial advice.  
- **Interpretation**: Financially stable savers who lean on guidance to stay on track.

---

## Cluster 1 – **Tight Balancers**
- **Income**: ~3951  
- **Expenses**: ~2806  
- **Savings Rate**: ~17%  
- **Credit Score**: ~678  
- **Behavior**: Higher debt-to-income ratio, lower savings rate, still manages to balance expenses.  
- **Interpretation**: Households living closer to the edge, using more credit, lower advice reliance.

---

## Cluster 2 – **Balanced Performers**
- **Income**: ~4052  
- **Expenses**: ~3304  
- **Savings Rate**: ~23%  
- **Credit Score**: ~673  
- **Behavior**: Higher essential spending, solid savings rate, decent emergency funds.  
- **Interpretation**: Typical middle-income families—stable, but sensitive to shocks.

---

## Cluster 3 – **Overspenders (Savings Floored to Zero)**
- **Income**: ~3434  
- **Expenses**: ~3273  
- **Savings Rate**: ~17% (naive)  
- **Credit Score**: ~680  
- **Behavior**: Expenses often match or exceed income → **naive savings negative, floored to 0 in dataset**.  
- **Interpretation**: Struggle to save despite reasonable income. Appear financially stressed with little buffer.

---

## Cluster 4 – **Capable but Disengaged**
- **Income**: ~4199  
- **Expenses**: ~2808  
- **Savings Rate**: ~25%  
- **Credit Score**: ~687  
- **Behavior**: Strong income-expense balance, yet **financial_advice_score is very low (~24)**.  
- **Interpretation**: Financially capable, but disengaged with planning or guidance. Savings exist but little structured advice use.

---

## Key Takeaway
- **Clusters 0, 2, 4**: Savers with varying levels of advice reliance.  
- **Cluster 1**: Tight budgets with higher debt exposure.  
- **Cluster 3**: At risk — overspending leads to naive negative savings → floored to 0.  

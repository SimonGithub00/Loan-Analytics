<p align="center">
  <img src="assets/banner.svg" alt="Loan Analytics banner" width="100%" />
</p>

# Loan Analytics

Loan Analytics applies statistical methods and machine learning to the public **Loan Default Dataset** (~148k loan applications, 34 variables) to analyze and predict loan default risk. The notebook profiles the data, quantifies missing values, and builds a clean, fully imputed numerical dataset that serves as the foundation for default-risk modeling.

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-11557c" />
  <img src="https://img.shields.io/badge/Seaborn-4E9A06" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/missingno-555555" />
</p>

---

## Features

- **Variable profiling**: separates numerical from categorical variables automatically
- **Descriptive statistics**: summary table with mean, standard deviation, quartiles, min and max
- **Missing-data analysis**: missingno matrix plus a per-column missing-value report
- **Row filtering**: drops records with more than 5 missing fields
- **KNN imputation**: fills the remaining gaps in the numerical features with `KNNImputer` (k = 3)
- **Data-insight figures**: missing values per column, default rate by category, repaid vs defaulted distributions and a correlation heatmap, all reproducible with `scripts/make_figures.py`
- **Next step**: default-risk prediction models on the cleaned data (in progress)

---

## Visualization

```mermaid
flowchart LR
    A[Loan_Default.csv<br/>148,670 rows] --> B[Load with pandas]
    B --> C[Variable typing<br/>numerical vs categorical]
    C --> D[Descriptive statistics]
    C --> E[Missing-value analysis<br/>missingno matrix + report]
    E --> F[Drop rows with<br/>more than 5 missing values]
    F --> G[KNN imputation<br/>numerical features, k=3]
    G --> H[Clean dataset]
    H -.-> I[Default-risk modeling]
```

### Key findings

![Default rate by category](assets/figures/02-default-rate-by-category.png)

About **1 in 4 loans defaults** (24.6%). Virtually every loan scored by the **EQUI** credit bureau defaulted (99.99% of 15,298), compared with about 16% for the other bureaus, which makes it the strongest single signal in the data. Type-2 loans and the North-East region also sit above the average.

<table>
  <tr>
    <td width="50%"><b>Missing values per column</b><br/><img src="assets/figures/01-missing-by-column.png" alt="Missing values per column" /></td>
    <td width="50%"><b>Correlation matrix</b><br/><img src="assets/figures/04-correlation-heatmap.png" alt="Correlation heatmap" /></td>
  </tr>
</table>

Up to 27% of the pricing fields (upfront charges, interest rate, spread) are missing. `Interest_rate_spread` is missing for **every** defaulted loan, so its missingness alone gives away the target. Any model has to handle this leakage explicitly.

![Repaid vs defaulted distributions](assets/figures/03-distributions-by-status.png)

Defaulted loans skew towards lower incomes, smaller loan amounts, loan-to-value ratios near 100% and debt-to-income ratios above 50.

### Notebook screenshots

**Missing-value matrix**: white gaps mark missing entries across all 34 variables

![Missing-value matrix](assets/screenshots/01-missing-values-matrix.png)

<table>
  <tr>
    <td width="60%"><b>Summary statistics</b><br/><img src="assets/screenshots/02-summary-statistics.png" alt="Summary statistics" /></td>
    <td width="40%"><b>Row filtering</b><br/><img src="assets/screenshots/03-row-filtering.png" alt="Row filtering output" /></td>
  </tr>
</table>

---

## Getting Started

**Requirements:** Python 3.11+

```bash
git clone <repository-url>
cd Loan-Analytics

python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook final.ipynb
```

Run the cells from top to bottom. The per-row missing-value count and the KNN imputation take a few minutes on the full dataset.

To regenerate the README figures:

```bash
python scripts/make_figures.py   # writes PNGs to assets/figures/
```

---

## Dataset Description

| Variable | Description |
|----------|-------------|
| ID | client loan application id |
| year | year of loan application |
| loan_limit | loan type: conforming (cf) or non-conforming (ncf) |
| Gender | applicant’s gender (male, female, joint, unknown) |
| approv_in_adv | approved in advance (pre, nopre) |
| loan_type | type of loan (type1, type2, type3) |
| loan_purpose | loan purpose (p1, p2, p3, p4) |
| Credit_Worthiness | credit worthiness (l1, l2) |
| open_credit | open credit accounts (opc, nopc) |
| business_or_commercial | business/commercial loan (ob/c) or personal (nob/c) |
| loan_amount | amount borrowed |
| rate_of_interest | loan interest rate |
| Interest_rate_spread | difference vs benchmark rate |
| Upfront_charges | initial charges |
| term | loan duration in months |
| Neg_ammortization | negative amortization allowed (yes/no) |
| interest_only | interest-only option (yes/no) |
| lump_sum_payment | lump sum payment required (yes/no) |
| property_value | financed property value |
| construction_type | construction type (site built / manufactured home) |
| occupancy_type | primary / secondary / investment property |
| Secured_by | type of collateral (home, land) |
| total_units | number of property units (1–4) |
| income | applicant annual income |
| credit_type | credit type (CIB, CRIF, EXP, EQUI) |
| Credit_Score | applicant’s credit score |
| co-applicant_credit_type | co-applicant’s credit type |
| age | applicant’s age |
| submission_of_application | application submitted to institution or not |
| LTV | loan-to-value ratio |
| Region | geographic region |
| Security_Type | security backing the loan (direct/indirect) |
| Status | loan defaulted (1) or not (0) |
| dtir1 | debt-to-income ratio |

---

## Project Structure

```text
Loan-Analytics/
├── assets/
│   ├── banner.svg         # README banner
│   ├── figures/           # Data-insight charts generated by scripts/make_figures.py
│   └── screenshots/       # Notebook output screenshots used in this README
├── scripts/
│   └── make_figures.py    # Builds the README figures from the dataset
├── final.ipynb            # Main analysis notebook (EDA, cleaning, imputation)
├── Loan_Default.csv       # Loan Default Dataset (input data)
├── requirements.txt       # Python dependencies
├── LICENSE                # Proprietary license
└── README.md              # Project overview
```

---

## License

Copyright (c) 2026. All rights reserved. This is proprietary software, see [LICENSE](LICENSE) for details.

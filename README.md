# Intelligent Financial Fraud Detection System

A machine learning project that detects fraudulent mobile money transactions in the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) dataset: 6.3 million simulated transactions, of which only 0.129% are fraudulent.

The project covers the full workflow, from exploratory data analysis and feature engineering to model training, comparison with a simple rule-based baseline, and an honest discussion of the dataset's limitations.

## Results

On a held-out test set of 554,082 transactions containing 1,643 frauds:

| Model | Frauds caught | Missed | False alarms | Recall | Precision | F1-score |
|---|---|---|---|---|---|---|
| Baseline rule (`amount == oldbalanceOrg`) | 1,607 | 36 | 0 | 97.81% | 100% | 0.9889 |
| **Random forest** (all features) | **1,637** | **6** | **0** | **99.63%** | **100%** | **0.9982** |
| Random forest (without the `empties_account` shortcut) | 1,636 | 7 | 0 | 99.57% | 100% | 0.9979 |

The random forest caught 30 of the 36 frauds that the rule missed, without raising a single false alarm. Even without the strongest engineered feature, it learned the fraud pattern from the other engineered features.

## Key findings

- **Fraud only occurs in TRANSFER and CASH_OUT transactions.** CASH_IN, DEBIT and PAYMENT contain no fraud.
- **Fraudsters empty the victim's account.** In 97.8% of frauds the amount equals the sender's whole balance, and every TRANSFER or CASH_OUT transaction with this pattern is fraudulent.
- **The most useful signals are relationships between columns.** The engineered features `empties_account` (correlation with fraud 0.989) and `errorBalanceOrig` were the two most important features, while the strongest original column reached only 0.348.
- **Accuracy is misleading.** A model that labels every transaction as legitimate is 99.7% accurate, so models are compared on recall, precision and F1-score.
- **Fraud happens around the clock, legitimate activity does not.** At night (03:00–06:59) the fraud rate rises to between 40% and 58%.

## Limitations

- **Simulated data.** PaySim's fraudsters always take the whole balance, which makes near-perfect detection possible. Real fraud is far less predictable, so these scores should not be expected on real data.
- **Random train/test split.** In `02_modeling.ipynb`, transactions from the whole month appear in both the training and test sets, which can make results slightly optimistic. `03_improvements.ipynb` addresses this with a time-based split.

## Project structure

| Notebook | Contents |
|---|---|
| [`01_eda.ipynb`](01_eda.ipynb) | Exploratory data analysis: data quality, fraud distribution, transaction types, amounts, account balances, correlation |
| [`02_modeling.ipynb`](02_modeling.ipynb) | Feature engineering, train/test split, baseline rule, random forest models, evaluation and conclusion |
| [`03_improvements.ipynb`](03_improvements.ipynb) | **In progress.** Time-based split (done), model comparison with logistic regression and XGBoost, and decision threshold tuning |

## How to run

**1. Get the data.** The dataset is not included in this repository because of its size (about 470 MB).

1. Download it from Kaggle: [PaySim synthetic financial dataset](https://www.kaggle.com/datasets/ealaxi/paysim1). A free Kaggle account is required.
2. Unzip it, rename the CSV file to `transactions.csv`, and place it in a `data/` folder:

```
data/
└── transactions.csv
```

**2. Create the environment** (tested with Python 3.9):

```bash
python3 -m venv fraud-3nv
source fraud-3nv/bin/activate
pip install -r requirements.txt
```

**3. Run the notebooks** in order, in VS Code or Jupyter, using the `fraud-3nv` environment as the kernel. Loading the data needs about 2–3 GB of memory, and training each random forest takes about a minute.

## Tools

Python, pandas, NumPy, Matplotlib, scikit-learn, XGBoost, Jupyter

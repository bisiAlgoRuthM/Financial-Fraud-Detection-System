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

### Time-based split and model comparison

A more realistic evaluation trains on days 1–17 and tests on days 18–31 (154,587 transactions, 3,624 frauds), where the fraud rate is 13 times higher than in training:

| Model | Caught | Missed | False alarms | Recall | Precision | F1-score |
|---|---|---|---|---|---|---|
| Baseline rule | 3,536 | 88 | 0 | 97.57% | 100% | 0.9877 |
| Logistic regression | 3,616 | 8 | 0 | 99.78% | 100% | 0.9989 |
| **Random forest** | **3,623** | **1** | **0** | **99.97%** | **100%** | **0.9999** |
| XGBoost | 3,621 | 3 | 2 | 99.92% | 99.94% | 0.9993 |

Performance did not drop under the time-based split, which reflects how consistently the simulated fraudsters behave. Even logistic regression reached 99.78% recall, because the engineered features make fraud easy to separate. Adjusting XGBoost's decision threshold showed the trade-off between missed frauds and false alarms (PR-AUC 0.9997), with about 0.7 giving the best balance.

## Key findings

- **Fraud only occurs in TRANSFER and CASH_OUT transactions.** CASH_IN, DEBIT and PAYMENT contain no fraud.
- **Fraudsters empty the victim's account.** In 97.8% of frauds the amount equals the sender's whole balance, and every TRANSFER or CASH_OUT transaction with this pattern is fraudulent.
- **The most useful signals are relationships between columns.** The engineered features `empties_account` (correlation with fraud 0.989) and `errorBalanceOrig` were the two most important features, while the strongest original column reached only 0.348.
- **Accuracy is misleading.** A model that labels every transaction as legitimate is 99.7% accurate, so models are compared on recall, precision and F1-score.
- **Fraud happens around the clock, legitimate activity does not.** At night (03:00–06:59) the fraud rate rises to between 40% and 58%.

![Transactions and fraud rate by hour of day](images/fraud_by_hour.png)

- **The fraud rate rises sharply for large amounts**, from below 1% under 1 million to about 5% at 10 million or more (TRANSFER and CASH_OUT only).

![Fraud rate by amount range](images/fraud_rate_by_amount.png)

## Limitations

- **Simulated data.** PaySim's fraudsters always take the whole balance, which makes near-perfect detection possible. Real fraud is far less predictable, so these scores should not be expected on real data.
- **Random train/test split.** In `02_modeling.ipynb`, transactions from the whole month appear in both the training and test sets. `03_improvements.ipynb` addresses this with a time-based split.
- **Default model settings.** The models were not tuned, which would matter more on real data.

## Project structure

| Notebook | Contents |
|---|---|
| [`01_eda.ipynb`](01_eda.ipynb) | Exploratory data analysis: data quality, fraud distribution, transaction types, amounts, account balances, correlation |
| [`02_modeling.ipynb`](02_modeling.ipynb) | Feature engineering, train/test split, baseline rule, random forest models, evaluation and conclusion |
| [`03_improvements.ipynb`](03_improvements.ipynb) | Time-based split, comparison of logistic regression, random forest and XGBoost, and decision threshold analysis |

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

## Next step

Apply the same approach to real transaction data, such as the Kaggle Credit Card Fraud Detection or IEEE-CIS Fraud Detection datasets, where fraud patterns are less predictable.

## Tools

Python, pandas, NumPy, Matplotlib, scikit-learn, XGBoost, Jupyter

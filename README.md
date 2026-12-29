# Online Retail Customer Analytics: Segmentation, Market Basket Analysis & Repeat-Purchase Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![mlxtend](https://img.shields.io/badge/mlxtend-Apriori%20%7C%20FP--Growth-informational)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Online%20Retail-blue)
![License](https://img.shields.io/badge/License-MIT-green)

This project is an end-to-end customer analytics study of a UK online gift retailer. It uses one year of transactions: 541,909 invoice lines from 4,300+ customers in more than 35 countries. It answers three business questions:

| Question | Method | Answer |
|---|---|---|
| **Who are our customers?** | RFM features + K-Means | 4 segments. **16% of customers ("Champions") generate 64% of revenue** |
| **What is bought together?** | Apriori & FP-Growth on 16,579 real baskets | 347 rules. Matching product sets have lifts of up to **86** |
| **Who will buy again?** | Temporal train/test design, 5 classifiers | **0.75 ROC-AUC**. **91%** of the model's top-20% picks return (59% base rate) |

## 1. Customer segmentation (RFM + K-Means)

<p align="center">
  <img src="assets/customer_segments.png" alt="Segments in PCA space, share of customers vs revenue, and segment profiles" width="100%">
</p>

Recency, Frequency and Monetary value are computed per customer, **log-transformed** (Frequency and Monetary have skewness 12 and 20) and standardised. K-Means is then fitted with k = 4, chosen using the elbow curve, the silhouette score and interpretability:

| Segment | Customers | Median recency | Median orders | Median spend | Share of revenue |
|---|---|---|---|---|---|
| **Champions** | 686 (16%) | 8 days | 10 | £3,715 | **64.0%** |
| **Loyal** | 1,182 (27%) | 52 days | 4 | £1,358 | 24.4% |
| **New / Promising** | 820 (19%) | 17 days | 2 | £467 | 5.1% |
| **Hibernating** | 1,646 (38%) | 173 days | 1 | £297 | 6.5% |

Revenue is highly concentrated: **the top 20% of customers account for 75% of sales**. The notebook maps each segment to a marketing action, for example loyalty perks for Champions, cross-selling for Loyal customers, second-purchase incentives for new ones, and cheap win-back campaigns for hibernating ones.

<p align="center">
  <img src="assets/sales_overview.png" alt="Monthly revenue, revenue by country, and customer revenue concentration" width="100%">
</p>

## 2. Market basket analysis

<p align="center">
  <img src="assets/association_rules.png" alt="Support vs confidence for all rules, and the top product pairs by lift" width="100%">
</p>

Each **invoice is a basket**. The analysis uses 16,579 UK invoices and 3,614 products. Frequent itemsets are found at ≥ 1% support, and rules are kept at ≥ 50% confidence.

- **The strongest associations are "complete the set" purchases.** Herb markers (thyme → rosemary, 94% confidence, lift 86), Regency tea plates and teacups, and the rooms of *Poppy's Playhouse*. These suggest bundles, "complete the set" recommendations and stock planning.
- **Apriori vs FP-Growth:** both return the identical 1,052 itemsets. Here, mlxtend's vectorised Apriori (1.8 s) was faster than FP-Growth (4.3 s), because at 1% support no itemset is longer than 4 items. Apriori's default memory mode, however, took over 3 minutes on the same data.

## 3. Repeat-purchase prediction, without leakage

<p align="center">
  <img src="assets/repeat_purchase_model.png" alt="Test-set ROC curves and logistic regression coefficients" width="90%">
</p>

**Design:**
- **Features:** each customer's behaviour *before* 1 September 2011 (RFM, tenure, average order value, basket size, product variety, cancellations, country).
- **Target:** did they buy again between September and 9 December 2011, the pre-Christmas peak?
- **Evaluation:** a 75/25 stratified split, with 5-fold CV on the training set for model selection.

| Model | CV ROC-AUC | Test ROC-AUC | Precision in top 20% |
|---|---|---|---|
| **Logistic regression** | **0.743** | **0.748** | **90.9%** |
| SVM (RBF kernel) | 0.735 | 0.732 | 87.9% |
| Gaussian Naive Bayes | 0.732 | 0.738 | 90.3% |
| Random forest | 0.729 | 0.734 | 89.1% |
| Gradient boosting | 0.712 | 0.718 | 89.7% |
| *Recency only (baseline)* | | *0.698* | |

**The simplest model wins.** After the log transform, the relationships are close to linear, and with about 2,500 training customers the tree models have little to gain. Purchase frequency is by far the strongest signal.

## What changed from the first version

The first version was a course assignment covering several data-mining techniques, and some of its results were not valid:

- **The 99.9% SVM accuracy came from target leakage.** "High value" was defined as `Monetary` > 75th percentile and then predicted *from `Monetary`*. The notebook now shows that a one-split decision tree gets 99.95% on that label. It replaces the label with a genuine forecasting task.
- **The SVM's PCA was fitted on scaled data but applied to unscaled data.**
- **The association rules were mined from each customer's top-10 products, not from real baskets.** That approach found only 2 rules. Invoice-level baskets find 347.
- **K-Means ran on raw, heavily skewed RFM values**, so a handful of wholesale accounts dominated. It now runs on log-transformed RFM, and the segments are named and profiled.
- **Cleaning was incomplete.** Postage, fees, manual adjustments, vouchers and zero-price lines are now removed, and every step is logged.
- **The notebook didn't run end to end** (a missing import and a reference to a column that didn't exist). Similarity-matrix heatmaps of arbitrary customers, which carried no information, were removed. Everything is now one documented, re-executed notebook.

## Project structure

```
├── customer_analytics.ipynb   # cleaning → sales overview → RFM segmentation → basket analysis → repeat-purchase model
├── assets/                    # Figures used in this README
├── data/                      # data.csv goes here (not committed)
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/allyyahmad/customer-segmentation-market-basket.git
cd customer-segmentation-market-basket
pip install -r requirements.txt
kaggle datasets download -d carrie1/ecommerce-data -p data --unzip
```

Alternatively, download `data.csv` manually from [Kaggle](https://www.kaggle.com/datasets/carrie1/ecommerce-data) and put it in `data/`. The same data is also available as an Excel file from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail). The full notebook runs in about 2 minutes.

## License

Code: [MIT](LICENSE). Data: *Online Retail* by Daqing Chen, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

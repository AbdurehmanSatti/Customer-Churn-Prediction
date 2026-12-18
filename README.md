# Customer Churn Prediction for an Online Retailer

Predicting which customers of an online retailer will stop buying, using transaction data and product text from the **UCI Online Retail II** dataset (1,067,371 transaction lines, Dec 2009 to Dec 2011). The final model is available through a small **Streamlit** web app.

Final project for **Data Science (CSC487)**, BS IT 7A, Bahria University Islamabad, Fall 2026.

## Summary

- **Problem:** binary classification. A customer is *churned* if they placed no order in the three months after the cutoff date of 10 September 2011.
- **Data:** after cleaning, 776,579 transaction lines from 5,852 customers remained. 5,256 customers were labelled, and 56.4% of them churned.
- **Features:** 12 customer-level features (Recency, Frequency, Monetary, order size, product variety, recent activity, buying rhythm and more), built only from orders before the cutoff so there is no data leakage.
- **Models:** majority-class baseline, Logistic Regression and K-Nearest Neighbours, compared with 5-fold cross-validation.
- **Text processing:** product descriptions were cleaned, tokenised, lemmatised and turned into TF-IDF features. They did not improve the results.

### Results on 1,052 unseen test customers

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (always churned) | 0.565 | 0.565 | 1.000 | 0.722 | 0.500 |
| **Logistic Regression (final)** | **0.727** | **0.744** | **0.788** | **0.765** | **0.801** |
| KNN (k = 71) | 0.738 | 0.746 | 0.811 | 0.777 | 0.793 |

Text features, outlier capping and PCA did not improve the results. The model helps most for customers who ordered in the last 90 days. The report explains the limits of this work in detail.

| Confusion matrix | ROC curves | Feature importance |
|:---:|:---:|:---:|
| <img src="figures/fig_confusion_matrix.png" width="260"> | <img src="figures/fig_roc_curves.png" width="260"> | <img src="figures/fig_permutation_importance.png" width="260"> |

## Project structure

```
app.py                 Streamlit web app
churn_model_2y.pkl     Saved model (log transform + scaler + Logistic Regression)
requirements.txt       Python packages
notebooks/             Jupyter notebooks, one per step
figures/               Charts produced by the notebooks
data/                  Data files 
```

**Step 0: get the original dataset**
1. Download `online_retail_II.xlsx` from the UCI repository: https://archive.ics.uci.edu/dataset/502/online+retail+ii
2. Put it in the `data/` folder, so the path is `data/online_retail_II.xlsx`.

**Run the notebooks in this order** (open them in Jupyter from inside the `notebooks/` folder):

| Order | Notebook | What it does | Creates |
|---:|---|---|---|
| 1 | `01_load_data.ipynb` | Loads and merges the two Excel sheets | `online_retail_2y.csv` |
| 2 | `02_eda.ipynb` | EDA of the raw data | figures only |
| 3 | `03_cleaning.ipynb` | Data cleaning | `online_retail_2y_clean.csv`, `cleaning_log.csv` |
| 4 | `04_feature_engineering.ipynb` | Customer features and churn label | `customer_features_2y.csv` |
| 5 | `09_extra_features.ipynb` | Six additional features | `customer_features_2y_v2.csv` |
| 6 | `05_feature_analysis.ipynb` | Distributions, correlation, outliers | figures only |
| 7 | `06_visualisation_cleaning.ipynb` | Raw vs cleaned data charts | figures only |
| 8 | `07_text_processing.ipynb` | Text processing (NLP) | `customer_text_2y.csv` |
| 9 | `08_modelling.ipynb` | Train/test split, models, evaluation | `train_2y.csv`, `test_2y.csv`, `churn_model_2y.pkl` |

`00_project_overview.ipynb` is only an overview and does not need to be run. Note that the file numbers are not the run order: `09_extra_features` must run before `05` and `08`, because they use its output.

## How to run

1. Install Python 3.13 (the project was built with 3.13.9).
2. Install the packages:

```bash
pip install -r requirements.txt
```

3. Run the notebooks as described above (optional), then start the web app from the project folder:

```bash
streamlit run app.py
```

The app asks for one customer's purchase history (orders, money spent, days since the last order and so on) and shows the churn probability and a high or low risk label.

## Tech

Python, pandas, NumPy, scikit-learn, NLTK, Matplotlib, Seaborn, Streamlit, Jupyter.

## Team

| Member | Role |
|---|---|
| Raja Abdurrehman Momin Satti | Feature engineering, text processing, modelling and frontend |
| Muhammad Ehsan | EDA and visualisation |
| Noor Ullah | Data collection, preprocessing and cleaning |

Course: Data Science (CSC487), submitted to Ms. Iqra Javed, Department of Computer Science, Bahria University Islamabad.

## Data source

D. Chen, "Online Retail II", UCI Machine Learning Repository, 2012. https://doi.org/10.24432/C5CG6D (CC BY 4.0).

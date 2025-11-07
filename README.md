Universal Bank - Personal Loan AI Dashboard

This Streamlit app helps the Marketing Head:

- Visualize key customer insights (5 charts)
- Train & compare 3 ML models:
  - Decision Tree
  - Random Forest
  - Gradient Boosted Tree
- Evaluate metrics:
  - Training & Testing Accuracy
  - Precision, Recall, F1-Score
  - AUC
  - 5-fold Cross-Validation Accuracy
  - ROC curves (all models on one chart)
  - Confusion matrices (train & test)
  - Feature importance
- Upload new customer data, predict Personal Loan uptake, and download labeled output.

Run locally:
1. pip install -r requirements.txt
2. streamlit run app.py

Deploy on Streamlit Cloud:
1. Push these files (no folders) to GitHub.
2. On Streamlit Cloud, select the repo and set app.py as the main file.

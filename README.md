# Loan Approval Prediction Using Decision Tree Classification

An educational machine learning project that evaluates how well a decision tree predicts recorded loan approval labels in an applicant-level dataset.

## Project overview

The workflow examines data quality and class distribution, compares an unrestricted Gini decision tree with a cross-validated entropy tree, and reviews held-out classification results. Numerical predictors are passed through and categorical predictors are one-hot encoded inside a scikit-learn pipeline. A stratified train/test split and five-fold cross-validation are used.

## Reported results

The project report describes a dataset of 800 records and 14 columns, with 486 approvals and 314 rejections. It reports no missing cells or exact duplicate rows. The applicant identifier is excluded from model inputs.

| Model | Test accuracy |
| --- | ---: |
| Unrestricted Gini baseline | 79.0% |
| Cross-validated entropy tree, `ccp_alpha=0.005` | 82.5% |

The selected model's approval-class F1 was 0.854. It classified 165 of 200 held-out records correctly, with 16 predicted approvals among records labeled rejected and 19 predicted rejections among records labeled approved. Training accuracy was 99.0%, leaving a substantial train/test gap.

These are results reported in the project report. The dataset was not included in this repository, so the results have not been regenerated here.

## Run the analysis

1. Install the packages listed in `requirements.txt`.
2. Obtain the project CSV separately and save it locally. The dataset source and collection process were not verified in the project report.
3. Run:

   ```bash
   python loan_analysis.py path/to/loan_approval_decision_tree.csv
   ```

The CSV must contain `Applicant_ID` and a `Loan_Approved` column with `Yes` and `No` labels. Other columns are used as predictors. The script writes `results.json`, `statistics.csv`, `importance.csv`, and `cross_validation.csv` under `analysis_output/`.

## Limitations

- The dataset provenance, sampling frame, collection period, and some variable definitions are unknown.
- Results use one previously examined stratified split and do not establish performance on new institutions or periods.
- Approval labels are not repayment outcomes. The model does not estimate default risk.
- The model retains a substantial training/test accuracy gap.
- Fairness, calibration, and financial costs were not evaluated.
- This is an educational analysis, not a lending decision system. It should not be used to make autonomous credit decisions.

## Tools

Python, pandas, NumPy, scikit-learn

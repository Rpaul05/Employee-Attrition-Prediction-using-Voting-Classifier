# Employee Attrition Prediction using Voting Classifier

Identifying employees who are likely to resign by combining Random Forest, Gradient Boosting and XGBoost with three types of voting.

## Results (294 unseen employees, 47 leavers)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Hard voting | 0.50 | 0.847 | 0.571 | 0.170 | 0.262 | – |
| Hard voting | tuned | 0.833 | 0.479 | 0.489 | 0.484 | – |
| Soft voting, simple | 0.50 | 0.850 | 0.600 | 0.191 | 0.290 | 0.797 |
| Soft voting, simple | 0.31 | 0.850 | 0.541 | 0.426 | 0.476 | 0.797 |
| Soft voting, weighted | 0.50 | 0.850 | 0.600 | 0.191 | 0.290 | 0.797 |
| **Soft voting, weighted** | **0.28** | **0.837** | **0.490** | **0.532** | **0.510** | **0.797** |

- **Weighted soft voting** is the selected model
- Choosing the right threshold matters more than the type of voting
- **Main risk factors:** overtime, no stock options, low job satisfaction
- With only 47 leavers in the test set, small differences are not meaningful. Logistic regression performs just as well in cross-validation (0.842 against 0.834)

![Evaluation](images/evaluation.png)
![Risk drivers](images/risk_drivers.png)

## Workflow

1. **EDA** – attrition by demographics, role, pay, tenure and satisfaction
2. **Train/test split** – 80/20, stratified
3. **Feature engineering** – pay relative to job level, promotion wait, job hopping, average satisfaction
4. **Training** – three base models against dummy and logistic baselines
5. **Tuning** – randomised search per model, thresholds on out-of-fold predictions
6. **Voting** – hard, soft simple and soft weighted
7. **Evaluation** – accuracy, precision, recall, F1, ROC-AUC with confidence interval

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/attrition_voting_classifier.ipynb
```

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost

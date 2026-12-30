# 👥 Employee Attrition Prediction using Voting Classifier

A machine learning project focused on identifying employees who are likely to leave an organization using ensemble classification techniques.

The project combines three machine learning algorithms — **Random Forest, Gradient Boosting, and XGBoost** — through a Voting Classifier to predict employee attrition.

It explores three ensemble strategies: **Hard Voting, Simple Soft Voting, and Weighted Soft Voting**. The objective is to identify employees at higher risk of leaving while balancing precision and recall through probability-threshold optimization.

---

## 📊 Model Performance

The models were evaluated on **294 unseen employees**, including **47 employees who left the organization**.

### Voting Classifier Comparison

| Model | Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Hard Voting | 0.50 | 0.847 | 0.571 | 0.170 | 0.262 | – |
| Hard Voting | Tuned | 0.833 | 0.479 | 0.489 | 0.484 | – |
| Soft Voting (Simple) | 0.50 | 0.850 | 0.600 | 0.191 | 0.290 | 0.797 |
| Soft Voting (Simple) | 0.31 | 0.850 | 0.541 | 0.426 | 0.476 | 0.797 |
| Soft Voting (Weighted) | 0.50 | 0.850 | 0.600 | 0.191 | 0.290 | 0.797 |
| **Soft Voting (Weighted)** | **0.28** | **0.837** | **0.490** | **0.532** | **0.510** | **0.797** |

### Selected Model

<badge>Selected approach</badge>

**Weighted Soft Voting Classifier with a classification threshold of 0.28.**

The selected configuration provides the highest recall and F1 score among the reported voting configurations.

### Key Findings

- **Weighted Soft Voting** was selected as the final ensemble approach.
- The tuned weighted soft-voting model achieved an F1 score of **0.510** and recall of **0.532**.
- Selecting an appropriate classification threshold has a substantial impact on attrition detection performance.
- The main employee attrition risk factors identified include:
  - Overtime
  - Lack of stock options
  - Low job satisfaction
- The test set contains only 47 employees who left, so small differences in evaluation metrics should not be interpreted as definitive evidence of model superiority.
- Logistic Regression performs comparably in cross-validation, with a reported score of **0.842**, compared with **0.834** for the voting approach.

---

## 🧠 Understanding Voting Classification

Voting is an ensemble learning technique that combines predictions from multiple classification models to produce a final classification.

Instead of relying on a single algorithm, a Voting Classifier aggregates the outputs of several models.

This project uses three base classifiers:

1. Random Forest Classifier
2. Gradient Boosting Classifier
3. XGBoost Classifier

Three voting strategies are explored.

### 1. Hard Voting

Hard Voting combines the class predictions made by individual classifiers.

Each model predicts a class label, and the final prediction is determined by majority voting.

For example:

| Model | Prediction |
|---|---|
| Random Forest | 1 (Attrition) |
| Gradient Boosting | 0 (No Attrition) |
| XGBoost | 1 (Attrition) |
| **Final Prediction** | **1 (Attrition)** |

The majority class becomes the final prediction.

### 2. Soft Voting (Simple)

Soft Voting combines the predicted probabilities from individual classifiers.

The average probability is calculated, and the final class is determined using a classification threshold.

For three classifiers:

\[
P_{\text{final}} =
\frac{P_{RF}+P_{GB}+P_{XGB}}{3}
\]

Where:

- \(P_{RF}\) = Random Forest probability
- \(P_{GB}\) = Gradient Boosting probability
- \(P_{XGB}\) = XGBoost probability

### 3. Soft Voting (Weighted)

Weighted Soft Voting assigns different importance weights to the individual classifiers.

The final probability is calculated as:

\[
P_{\text{final}} =
\frac{
w_1P_{RF}+w_2P_{GB}+w_3P_{XGB}
}{
w_1+w_2+w_3
}
\]

Where:

- \(w_1,w_2,w_3\) represent the weights assigned to the classifiers.
- \(P_{RF},P_{GB},P_{XGB}\) represent their predicted attrition probabilities.

The final class is determined by comparing the combined probability with the selected classification threshold.

---

## 🎯 Importance of Threshold Optimization

A classification model generally uses a threshold of 0.50 to convert predicted probabilities into class labels.

However, employee attrition datasets are often imbalanced, meaning that employees who leave may represent a smaller proportion of the dataset.

Using the default threshold can result in many actual leavers being classified as employees who will stay.

This project explores threshold optimization to improve the detection of employees at risk of leaving.

### Default vs Tuned Threshold

| Configuration | Threshold | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Weighted Soft Voting (Default) | 0.50 | 0.600 | 0.191 | 0.290 |
| Weighted Soft Voting (Tuned) | 0.28 | 0.490 | 0.532 | 0.510 |

The tuned threshold improves recall from **0.191 to 0.532**, helping identify a larger proportion of employees who actually leave.

This comes with a reduction in precision, meaning more employees predicted to leave may not actually leave.

The threshold therefore represents a trade-off between detecting more potential leavers and generating unnecessary retention alerts.

---

## 📈 Visualizations

The project includes visualizations to evaluate classification performance and identify important factors associated with employee attrition.

### 1. Model Evaluation

![Model Evaluation](images/evaluation.png)

### 2. Employee Attrition Risk Drivers

![Risk Drivers](images/risk_drivers.png)

---

## ⚙️ Project Workflow

The project follows a structured machine learning pipeline.

### 1. Exploratory Data Analysis (EDA)

Analyzed employee attrition patterns across different categories.

Key areas examined:

- Employee demographics.
- Job roles and departments.
- Salary and compensation.
- Employee tenure.
- Job satisfaction.
- Relationship between workplace factors and attrition.

### 2. Train-Test Split

- Divided the dataset using an 80:20 ratio.
- Applied stratified sampling to preserve the class distribution.
- Reserved unseen employee records for final evaluation.

### 3. Feature Engineering

Created additional features to capture employee characteristics and potential attrition patterns.

The feature engineering process included:

- Pay relative to job level.
- Time since the last promotion.
- Job-hopping indicators.
- Average satisfaction.

### 4. Baseline Model Development

Established baseline performance using:

- Dummy Classifier.
- Logistic Regression.

These models provide reference points for evaluating the effectiveness of the ensemble classifiers.

### 5. Base Model Training

Developed three classification models:

**Random Forest Classifier**
- Combines multiple decision trees.
- Uses ensemble voting to generate class predictions.

**Gradient Boosting Classifier**
- Builds decision trees sequentially.
- Attempts to improve classification performance by learning from previous errors.

**XGBoost Classifier**
- Uses an optimized gradient boosting framework.
- Provides another boosting-based approach to classification.

### 6. Hyperparameter Tuning

- Applied randomized search independently to the three base classifiers.
- Optimized model configurations.
- Generated out-of-fold predictions for threshold selection.

### 7. Voting Classifier Construction

Implemented and compared three ensemble approaches:

1. Hard Voting.
2. Simple Soft Voting.
3. Weighted Soft Voting.

The objective was to understand how different voting strategies affect employee attrition detection.

### 8. Threshold Optimization

- Evaluated classification thresholds using out-of-fold predictions.
- Compared the performance of default and tuned thresholds.
- Examined the precision-recall trade-off.
- Selected the weighted soft-voting configuration with a threshold of 0.28.

### 9. Model Evaluation

Evaluated the models using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confidence intervals

Special attention was given to recall and F1 score because correctly identifying employees who may leave is an important objective of attrition prediction.

---

## 🗂️ Project Structure

The repository is organized into the following components:

```text
Employee-Attrition-Prediction-using-Voting-Classifier/
│
├── data/
│   └── <dataset-file>
│
├── notebooks/
│   └── attrition_voting_classifier.ipynb
│
├── images/
│   ├── evaluation.png
│   └── risk_drivers.png
│
├── requirements.txt
│
└── README.md

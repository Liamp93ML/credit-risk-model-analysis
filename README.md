# Machine Learning in Credit Risk Assessment

A comparative binary classification analysis implementing five machine learning (ML) models to predict loan default probability using 890,000+ observations from Lending Club.

## Overview

This is my MEconSc dissertation project analyzing different ML techniques to compare accuracy in credit risk modeling. The study compares ensemble-based approaches with traditional methods to determine which provides the best balance between accuracy, addressing class imbalance and identifying defaults.

**University**: University of Galway  
**Programme**: MEconSc - International Finance  
**Supervisor**: Professor John Cullinan  
**Submission Date**: July 2025

## Problem Statement

Credit default prediction is challenging due to class imbalance in the underlying dataset — most loans are successfully repaid, with defaults representing only 17% of cases. This project evaluates how different ML techniques handle this imbalance while maintaining model accuracy for identifying actual defaults.

## Models Implemented

- Decision Tree Classifier
- Random Forest Classifier
- Class-Weighted Random Forest
- Balanced Random Forest Classifier
- SMOTE Random Forest

## Key Results

| Model             | Accuracy  | AUC-ROC | Default Recall | F1-Score |
| ------------------|-----------|---------|----------------|----------|
| Decision Tree     | 96.0%     | 0.966   | 81%            | 0.87     |
| Random Forest     | 96.3%     | 0.971   | 82%            | 0.87     |
| Class-Weighted RF | 96.2%     | 0.971   | 81%            | 0.87     |
| **Balanced RF**   | 96.1%     | 0.971   | **89%**        | 0.88     |
| **SMOTE-RF**      | **96.4%** | 0.967   | 83%            | **0.88** |

**Key Finding**: Balanced Random Forest achieved the highest default recall (89%), making it most suitable for risk-averse scenarios. SMOTE-RF maintained the highest overall accuracy (96.4%).

## Dataset

- **Source**: Lending Club (via Kaggle)
- **Time Period**: Q1 2015 - Q4 2018
- **Total Observations**: 894,290 loans
- **Features**: 29 variables
  - Demographics (age, income, employment length)
  - Financial capacity (debt-to-income ratio, credit utilization)
  - Credit history (enquiries, derogatory marks)
  - Loan details (term, purpose, amount)
- **Target Variable**: Binary (Fully Paid = 0, Charged Off/Default = 1)
- **Class Distribution**: 82.68% non-default, 17.32% default

## Methodology

### Data Preparation
- Removed loans with insufficient history (< 12 months)
- Feature engineering: Created credit history variable
- Train-test split: 80% training (2015-2017), 20% testing (2018)
- Temporal constraint: Training precedes test period

### Addressing Class Imbalance
Five approaches tested:
1. **Baseline**: No adjustment
2. **Class Weighting**: Increased penalty for minority class
3. **SMOTE**: Synthetic minority over-sampling
4. **Balanced Random Forest**: Built-in balancing
5. **Hybrid**: SMOTE + Random Forest

### Evaluation Metrics
- Accuracy (overall correctness)
- AUC-ROC (sensitivity vs. false positives)
- Recall for defaults (minimizing missed defaults)
- F1-Score (precision-recall balance)

## Technologies Used

- **Language**: Python 3
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn
- **Imbalanced Learning**: Imbalanced-learn (SMOTE, Balanced Random Forest)
- **Visualization**: Matplotlib
- **Data Source**: Kagglehub

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- pandas==2.3.2
- numpy==1.26.4
- scikit-learn==1.7.1
- imbalanced-learn==0.14.0
- matplotlib==3.10.5
- kagglehub==0.2.7

## Usage

### Running the Analysis

```bash
python credit_risk_model.py
```

### Expected Output

The script will:
1. Download Lending Club dataset from Kaggle
2. Clean and prepare the data
3. Engineer features
4. Train five ML models
5. Print performance metrics for each model
6. Display classification reports and confusion matrices


## Key Findings & Conclusions

1. **Balanced Random Forest excels at recall**: Identifies 89% of defaults, suitable for conservative risk management where missing defaults is costly.

2. **SMOTE-RF maintains accuracy**: Achieves highest overall accuracy (96.4%) while maintaining strong default identification.

3. **Class imbalance handling is crucial**: All balancing techniques significantly outperform the baseline model.

4. **Trade-offs exist**: Maximizing recall for defaults slightly reduces overall accuracy, demonstrating the bias-variance trade-off.

## Project Structure

```
credit-risk-modeling/
├── README.md                          # Project documentation
├── credit_risk_model.py               # Main analysis script
├── requirements.txt                   # Package dependencies
├── .gitignore                         # Files to exclude from Git
├── Moran-Liam-IFP-Submission.pdf     # Full dissertation
└── data/                              # Data files (not in repo)
```

## Full Dissertation

For detailed methodology, statistical analysis, and comprehensive discussion, see the complete dissertation:

📄 **Moran-Liam-IFP-Submission.pdf**

## Author

**Liam Moran**  
MEconSc - International Finance Graduate  
University of Galway

📧 Email: Liampat93@gmail.com  
🔗 LinkedIn: [linkedin.com/in/liam-moran-meconsc25](https://www.linkedin.com/in/liam-moran-meconsc25)

## Acknowledgments

- Professor John Cullinan (Dissertation Supervisor)
- J.E. Cairnes School of Business & Economics, University of Galway
- Lending Club for providing public loan data
- The entire open-source ML community (Scikit-learn, Imbalanced-learn)

## License

This project is provided for educational purposes. The dissertation is the intellectual property of Liam Moran and University of Galway.
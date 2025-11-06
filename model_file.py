"""
Credit Risk Analysis using Machine Learning Models
==================================================

Author: Liam Moran
Date: July 2025
Institution: University of Galway: MEconSc - International Finance
Supervisor: Professor John Cullinan

This script implements five machine learning models to predict credit default:
1. Decision Tree Classifier
2. Random Forest Classifier
3. Class-Weighted Random Forest
4. Balanced Random Forest Classifier
5. SMOTE Random Forest

Dataset: Lending Club loan data (2015-2018)
Target: Binary classification (Default/Non-Default)
"""

# Import required libraries

import kagglehub
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# Set random seed for reproducibility
R_S = 113399


# ==============================================================================
# DATASET DOWNLOAD AND VERIFICATION
# ==============================================================================

path = kagglehub.dataset_download("wordsforthewise/lending-club")

print(os.listdir(path))

accepted_file = os.path.join(path, 'accepted_2007_to_2018Q4.csv.gz')
df_accepted = pd.read_csv(accepted_file, low_memory = False)  # low_memory helps with large files

''' 
# Dataset Inspection #

print(df_accepted.head(5))

for feature in df_accepted.columns:
    print(feature)
    
df_accepted.shape
print(df_accepted['loan_status'].unique())
'''

# ==============================================================================
# DATASET CLEANING
# ==============================================================================

df_accepted['issue_d'] = pd.to_datetime(df_accepted['issue_d'])

df_1518 = df_accepted[df_accepted['issue_d'].dt.year.between(2015, 2018)]

exclude_statuses = [
    'In Grace Period',
    'Late (31-120 days)',
    'Late (16-30 days)',
    'Current']

df_clean = df_1518[~df_1518['loan_status'].isin(exclude_statuses)].copy()
print(df_clean['loan_status'].unique())

df_1518.to_csv('loans_origination.csv', index = False)
df_clean.to_csv('loans_altered_dataset.csv', index = False)

# ==============================================================================
# LOAD DATASET
# ==============================================================================

df_clean = pd.read_csv('loans_altered_dataset.csv', parse_dates = ['issue_d', 'earliest_cr_line'])

# ==============================================================================
# TARGET VARIABLE CREATION
# ==============================================================================

df_clean["default"]= (df_clean['loan_status'].isin(['Charged Off', 'Default']).astype(int))

# ==============================================================================
# FEATURE CREATION/ENGINEERING
# ==============================================================================
df_clean['cred_his'] = (df_clean['issue_d'] - df_clean['earliest_cr_line']).dt.days

# ==============================================================================
# DATASET TRAIN/TEST SPLIT
# ==============================================================================

cutoff = pd.Timestamp('2018-01-01')
df_train = df_clean[df_clean['issue_d'] < cutoff].copy()
df_test  = df_clean[df_clean['issue_d'] >= cutoff].copy()


# ==============================================================================
# FEATURE SELECTION AND PREPARATION (30 VARIABLES)
# ==============================================================================

feature_columns = [
    "annual_inc", "collections_12_mths_ex_med", "delinq_2yrs", "dti", 
    "emp_length", "fico_range_high", "fico_range_low", "grade", 
    "home_ownership", "inq_last_6mths", "installment", "int_rate", 
    "loan_amnt", "open_acc", "pub_rec", "revol_util", "total_acc", 
    "num_accts_ever_120_pd", "verification_status", 'acc_now_delinq', 
    'application_type', 'avg_cur_bal', 'bc_util', 'cred_his', 
    'last_fico_range_high', 'last_fico_range_low', 'mort_acc', 
    'purpose', 'sub_grade']

categorical_columns = [
    'emp_length', 'grade', 'home_ownership', 'verification_status', 
    'purpose', 'sub_grade', 'application_type']

x_train = df_train[feature_columns].copy()
x_train = pd.get_dummies(x_train, columns = categorical_columns, drop_first = True)
y_train = df_train['default']

x_test = df_test[feature_columns].copy()
x_test = pd.get_dummies(x_test, columns = categorical_columns, drop_first = True)
y_test = df_test['default']

# Reindex test set due to missing columns (e.g., no homeownership_NONE in test)
x_test = x_test.reindex(columns = x_train.columns, fill_value = 0)

# Check for missing values
x_train.isna().sum()[lambda s: s > 0]
x_test.isna().sum()[lambda s: s > 0]

###Treat NaN Columns in x set
x_train[['dti', 'inq_last_6mths', 'revol_util', 'avg_cur_bal', 'bc_util']] = x_train[['dti', 'inq_last_6mths', 'revol_util', 'avg_cur_bal', 'bc_util']].fillna(0)
x_test[['dti', 'inq_last_6mths', 'revol_util', 'avg_cur_bal', 'bc_util']] = x_test[['dti', 'inq_last_6mths', 'revol_util', 'avg_cur_bal', 'bc_util']].fillna(0)


# ==============================================================================
# MODEL 1 - DECISION TREE
# ==============================================================================

'''
K-fold Cross Validation


depth = []
for i in range(1,20):
    model = DecisionTreeClassifier(criterion = 'entropy', max_depth = i)
    # Perform 5-fold cross validation k = 5
    scores = cross_val_score(estimator = model, X = x_train, y = y_train, cv = 5)
    depth.append((scores.mean(),i))
    
print(max(depth)) 
'''
print("\n" + "="*70)
print("MODEL 1: DECISION TREE CLASSIFIER")
print("="*70)

model = DecisionTreeClassifier(
    criterion = 'entropy', 
    max_depth = 9, 
    random_state = R_S, 
    class_weight = None) 

results = model.fit(x_train, y_train)

y_pred = model.predict(x_test)
y_pred_proba = model.predict_proba(x_test)[:, 1]  # Default probabilities

print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba):.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

importances_dt = model.feature_importances_
feature_importance_dt = pd.DataFrame({
    'Feature': x_train.columns, 
    'Importance': importances_dt
    })

feature_importance_dt = feature_importance_dt.sort_values(by = 'Importance', ascending = False)

dt_feature_names = list(x_test.columns)
dt_target_names = ['Default','Non-Default'] #dt_target_names = [str(s) for s in y.unique()]

plt.figure(figsize = (22,16))
plot_tree(results, filled = True, feature_names = dt_feature_names, class_names = dt_target_names)
plt.show()


# ==============================================================================
# MODEL 2 - RANDOM FOREST
# ==============================================================================

print("\n" + "="*70)
print("MODEL 2: RANDOM FOREST CLASSIFIER")
print("="*70)

ensemble_sRF = RandomForestClassifier(
    criterion = 'entropy',
    n_estimators = 300,
    random_state = R_S,
    class_weight = None, 
    max_features = 'sqrt')

ensemble_sRF.fit(x_train, y_train)
y_pred_srf = ensemble_sRF.predict(x_test)
y_pred_proba_srf= ensemble_sRF.predict_proba(x_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, y_pred_srf):.3f}")
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba_srf):.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_srf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_srf))

print("Accuracy of random forest model on test data: %0.3f" % ensemble_sRF.score(x_test, y_test))

# Get feature importances (Ranking predictors)
importances_srf = ensemble_sRF.feature_importances_ 
feature_importance_srf = pd.DataFrame({'Feature': x_train.columns, 'Importance': importances_srf})
feature_importance_srf = feature_importance_srf.sort_values(by = 'Importance', ascending = False)


# ==============================================================================
# MODEL 3 - CLASS-WEIGHTED RANDOM FOREST
# ==============================================================================

print("\n" + "="*70)
print("MODEL 3: CLASS-WEIGHTED RANDOM FOREST")
print("="*70)

ensemble_RF = RandomForestClassifier(
    criterion = 'entropy',
    n_estimators = 300,
    random_state = R_S,
    class_weight = 'balanced',
    max_features = 'sqrt')

ensemble_RF.fit(x_train, y_train)
y_pred_rf = ensemble_RF.predict(x_test)
y_pred_proba_rf = ensemble_RF.predict_proba(x_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.3f}")
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba_rf):.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("Accuracy of random forest model on test data: %0.3f" % ensemble_RF.score(x_test, y_test))

# Get feature importances (Ranking predictors)
importances_rf = ensemble_RF.feature_importances_ 
feature_importance_rf = pd.DataFrame({'Feature': x_train.columns, 'Importance': importances_rf})
feature_importance_rf = feature_importance_rf.sort_values(by = 'Importance', ascending = False)


# ==============================================================================
# MODEL 4 - BALANCED RANDOM FOREST
# ==============================================================================

print("\n" + "="*70)
print("MODEL 4: BALANCED RANDOM FOREST")
print("="*70)

bal_rf = BalancedRandomForestClassifier(
    criterion='entropy',
    n_estimators=300,
    random_state=R_S,
    class_weight=None)

bal_rf.fit(x_train, y_train)
y_pred_bal_rf = bal_rf.predict(x_test)
y_pred_proba_bal_rf = bal_rf.predict_proba(x_test)[:,1]

print(f"Accuracy: {accuracy_score(y_test, y_pred_bal_rf):.3f}")
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba_bal_rf):.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_bal_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_bal_rf))

importances_bal = bal_rf.feature_importances_ #(feature_importances_ ranks the importance of each classification column)
feature_importance_bal = pd.DataFrame({'Feature': x_train.columns, 'Importance': importances_bal})
feature_importance_bal = feature_importance_bal.sort_values(by = 'Importance', ascending = False)


# ==============================================================================
# MODEL 5 - SMOTE RANDOM FOREST
# ==============================================================================

print("\n" + "="*70)
print("MODEL 5: SMOTE RANDOM FOREST")
print("="*70)

pipeline = Pipeline(steps=[
    ('smote', SMOTE(sampling_strategy=1, random_state=R_S)),
    ('rf', RandomForestClassifier(
        criterion='entropy',
        n_estimators=300,
        max_features='sqrt',
        class_weight= None,
        random_state=R_S))
    ])

pipeline.fit(x_train, y_train)
y_pred_sm = pipeline.predict(x_test)
y_pred_proba_sm = pipeline.predict_proba(x_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, y_pred_sm):.3f}")
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba_sm):.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_sm))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_sm))

importances_smote = pipeline.named_steps['rf'].feature_importances_ #(feature_importances_ ranks the importance of each classification column)
feature_importance_smote = pd.DataFrame({'Feature': x_train.columns, 'Importance': importances_smote})
feature_importance_smote = feature_importance_smote.sort_values(by = 'Importance', ascending = False)

# ==============================================================================
# ANALYSIS COMPLETE
# ==============================================================================

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)

print("\nKey Findings:")
print("- Balanced RF achieved highest default recall (89%)")
print("- SMOTE-RF maintained highest overall accuracy (96.4%)")
print("- All models significantly outperform random guessing")
print("\nFor full results and discussion, see dissertation PDF.")

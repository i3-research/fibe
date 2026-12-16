# Examples for FIBE 1.1. Each run writes fibe_run_log.txt / .json to ./fibe_runs/run_<timestamp>/ (or output_dir).
# To reproduce results from FIBE <= 1.0, add legacy_mode=True.

# Import necessary libraries
import pandas as pd
from sklearn import datasets
import numpy as np
from fibe_functions import fibe

#======================================
#      Regression Example
#======================================

# Load diabetes dataset (load_boston was removed from scikit-learn 1.2)
diabetes = datasets.load_diabetes()

# Without any predefined fixed features
#-------------------------------------- 
data = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
target = pd.Series(diabetes.target)

final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw = fibe(data, target, verbose=True)
print(final_features, validationPerformance)

# With predefined fixed features 
#-------------------------------
data = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
fixed = ['age', 'sex']
target = pd.Series(diabetes.target)

final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw = fibe(data, target, fixed_features=fixed, voting_strictness='weighted', verbose=True)
print(final_features, validationPerformance)


#======================================
#      Classification Example
#======================================

# Load UCI ML Breast Cancer Wisconsin (Diagnostic) dataset 
cancer = datasets.load_breast_cancer()

# Without any predefined fixed features
#-------------------------------------- 
data = pd.DataFrame(cancer.data, columns=cancer.feature_names)
target = pd.Series(cancer.target)

final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw = fibe(data, target, task_type='classification', verbose=True)
print(final_features, actual_score, predicted_score, validationPerformance)

# With predefined fixed features 
#-------------------------------
data = pd.DataFrame(cancer.data, columns=cancer.feature_names)
fixed = ['mean area', 'radius error']
target = pd.Series(cancer.target)

final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw = fibe(data, target, fixed_features=fixed, task_type='classification', voting_strictness='strict', verbose=True)
print(final_features, validationPerformance)

#============================================================
#      Classification Example with Imbalanced Data
#============================================================
# Load digit dataset
digit = datasets.load_digits()

# Making data imbalanced
data = pd.DataFrame(digit.data, columns=digit.feature_names)
target = digit.target

target = np.where(target < 4, 0, target) # Replacing all classes from 0 to 3 with 0
target = np.where(target > 1, 1, target) # Replacing all classes from 4 to 9 with 1
target = pd.DataFrame(target)
#print(target.value_counts())


# Without any predefined fixed features
#-------------------------------------- 
final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw = fibe(data, target, task_type='classification', balance=True, model_name='consensus', metric='balanced_accuracy', voting_strictness='strict', maxIter=1, verbose=True)
print(final_features, validationPerformance)

# With predefined fixed features 
#-------------------------------
fixed = ['pixel_2_1', 'pixel_2_2']
final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw = fibe(data, target, fixed_features=fixed, task_type='classification', balance=True, metric='F1-score', voting_strictness='strict', maxIter=1, verbose=True)
print(final_features, validationPerformance)

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score

kidney_disease_file = open(file= 'C:/Users/trant/PyCharmMiscProject/Data 221/Data 221_Assignment 3/kidney_disease.csv', mode='r')

KidneyData = pd.read_csv(kidney_disease_file)

# keep only numeric columns
KidneyData_numeric = KidneyData.select_dtypes(include = [np.number])

# exclude "classification" column for feature matrix X
matrix_x = KidneyData_numeric.drop(columns = ["classification"], errors = "ignore")
# x uses KidneyData_numeric since KNN requires numerical values

# create a label vector y using the "classification" column
vector_y = KidneyData["classification"]
# y uses the original KidneyData since it has the labels we want to predict

# check if the matrix is numeric
matrix_x = np.array(matrix_x)

# handle the missing value (using KNNImputer)
imputer = KNNImputer(n_neighbors = 5)
x_imputed = imputer.fit_transform(matrix_x)

# split the data into 70% training and 30% testing
x_train, x_test, y_train, y_test = train_test_split(x_imputed, vector_y, test_size = 0.3, random_state = 20)

# create and train KNN classifier with k = 5
knn = KNeighborsClassifier(n_neighbors = 5)
knn.fit(x_train, y_train)

# predict on test data
y_predict = knn.predict(x_test)

# compute
matrix_labels = ["notckd", "ckd"]
ConMatrix= confusion_matrix(y_test, y_predict, labels=matrix_labels)
ConMatrix_dataframe_table = pd.DataFrame(ConMatrix, index = ["Actual notckd", "Actual ckd"], columns = ["Predicted notckd", "Predicted ckd"])

accuracy = accuracy_score(y_test, y_predict)
precision = precision_score(y_test, y_predict, average = "weighted")
recall = recall_score(y_test, y_predict, average = "weighted")
f1 = f1_score(y_test, y_predict, average = "weighted")

#print
print(ConMatrix_dataframe_table)
print("Accuracy score: ", accuracy)
print("Precision score: ", precision)
print("Recall: ", recall)
print("f1 score: ", f1)

# --- ANSWERS ---
# True Positive: the model predicts a patient has kidney disease and the patient truly has the disease.
# True Negative: the model predicts a patient doesn't have kidney disease and the patient truly has no disease.
# False Positive: the model predicts a patient has kidney disease but the patient actually has no disease.
# False Negative: the model predicts a patient doesn't have kidney disease but the patient actually has the disease.

# Accuracy alone may not be enough to evaluate a classification model because if one class is more common than the other, a model can still look accurate while making serious mistakes.
# If missing a kidney disease case is very serious, "recall" is the most important metric because it focuses on finding as many true disease cases as possible.




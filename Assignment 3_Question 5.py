import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.impute import KNNImputer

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

# different k values
k_values = [1, 3, 5, 7, 9]
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors = k)
    knn.fit(x_train, y_train)
    y_predict_k = knn.predict(x_test)

    accuracy_k = accuracy_score(y_test, y_predict_k)
    accuracies.append(accuracy_k)

result_table = pd.DataFrame({"k": k_values, "accuracy": accuracies})

print("Different Accuracies for Different K values")
print(result_table.to_string(index = False)) # remove the index of the table so that it looks better

# find the best k that gives the highest accuracy
highest_accuracy = max(accuracies)
best_k_value = k_values[accuracies.index(highest_accuracy)]

print("The best k value is: ", best_k_value)
print("Highest accuracy: ", highest_accuracy)

# --- ANSWERS ---
# 1. Changing k values controls how smooth or sensitive the KNN model is, which affects the trade-off between bias and variance.
# 2. Very small values of k (low bias, high variance) make the model overly sensitive to training data, capturing noise and outliers instead of the underlying pattern.
# 3. Very large values of k (high bias, low variance) make the model too simple and ignore local patterns, relying too heavily on the global average.

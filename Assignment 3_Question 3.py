import pandas as pd
from sklearn.model_selection import train_test_split

kidney_disease_file = open(file= 'C:/Users/trant/PyCharmMiscProject/Data 221/Data 221_Assignment 3/kidney_disease.csv', mode='r')

KidneyData = pd.read_csv(kidney_disease_file)

# exclude "classification" column for feature matrix X
matrix_x = KidneyData.drop(columns = ["classification"])

# create a label vector y using the "classification" column
vector_y = KidneyData["classification"]

# split the data into 70% training and 30% testing
x_train, x_test, y_train, y_test = train_test_split(matrix_x, vector_y, test_size = 0.3, random_state = 20)

print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)

# --- ANSWERS ---
# 1. We should not train and test a model on the same data because the model could only simply memorize the data rather than learning the generalized patterns.
# It leads to a phenomenon called "overfitting", which the model might give a misleading measure/ output of the performance.
# If it's applied to real-world situations, where there's many new, unseen data, an overfitting model will perform purely because it cannot apply its memorized rules onto new situations.

# 2. The purpose of testing set is to evaluate how well the trained model generalizes to new data.
# It provides an unbiased, final evaluation of a trained model's performance on unseen data that wasn't used during the training.


import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# ===========================================
# HOMEWORK: Student Pass/Fail Classifier
# ===========================================

# TODO 1: Load students.csv into a dataframe and print it
df = pd.read_csv("students.csv")
print(df.head())

# TODO 2: Define X (features) and y (target)
# Features: hours_studied, attendance, assignments_done
# Target: result

X = df[["hours_studied", "attendance", "assignments_done"]]                                            # X is attribute / capitalised / double big brackets
y = df["result"] 

# TODO 3: Split the data into training and testing sets (test_size=0.2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(len(X_train), len(X_test))

# TODO 4: Create a GaussianNB model and train it
model = GaussianNB()
model.fit(X_train, y_train)

# TODO 5: Make predictions on the test set and print accuracy
predictions = model.predict(X_test)
print("Predictions: ", predictions)
print("Actuals: ", list[any](y_test))
print(f"Accuracy: {accuracy_score(y_test, predictions)}")


# TODO 6: Predict - will a student pass if they studied 6 hours,
#          attended 80% of classes, and completed 7 assignments?
print("To check if a student will pass when they hours_studied = 6, attendance = 80, and assignments_done = 7:", model.predict([[1, 60, 5]]))

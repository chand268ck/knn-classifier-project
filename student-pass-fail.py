import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


data = {
    'StudyHours': [1,2,3,4,5,6,7,8,9,10],
    'Attendance': [40,45,50,55,60,65,70,75,80,90],
    'SleepHours': [8,7,7,6,6,6,5,5,5,4],
    'Result': ['Fail','Fail','Fail','Fail','Pass',
               'Pass','Pass','Pass','Pass','Pass']
}

df = pd.DataFrame(data)
print(df)

X = df[['StudyHours','Attendance','SleepHours']]
Y = df['Result']

print(X)
print(Y)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2,random_state=42)
print(X_train.shape)
print(X_test.shape)
scaler = StandardScaler()
X_train =scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print(X_train)
print(X_test)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train,y_train)
y_pred = knn.predict(X_test)
print(y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance Percentage: "))
sleep_hours = float(input("Enter Sleep Hours: "))

new_student = [[study_hours, attendance, sleep_hours]]

new_student_scaled = scaler.transform(new_student)

prediction = knn.predict(new_student_scaled)

print("Predicted Result:", prediction[0])
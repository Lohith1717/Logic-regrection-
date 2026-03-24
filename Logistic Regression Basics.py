import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    'Hours_Studied': [1,2,3,4,5,6,7,8,2.5,3.5,6.5,7.5],
    'Pass': [0,0,0,0,1,1,1,1,0,0,1,1]
}

df = pd.DataFrame(data)
print("\nDataset:\n", df)

X = df[['Hours_Studied']]
y = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nPredictions:", y_pred)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

new_data = [[2.5], [5.5], [7]]
pred = model.predict(new_data)
prob = model.predict_proba(new_data)

print("\nNew Predictions:", pred)
print("\nProbabilities:\n", prob)

plt.scatter(X, y)

X_test_range = np.linspace(0, 10, 100).reshape(-1,1)
y_prob = model.predict_proba(X_test_range)[:,1]

plt.plot(X_test_range, y_prob)
plt.xlabel("Hours Studied")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression Curve")
plt.show()
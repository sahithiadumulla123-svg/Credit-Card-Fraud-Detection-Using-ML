import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef

data = pd.read_csv("C:/Users/adumu/OneDrive/Desktop/mini prj credit card/creditcard.csv")


print(data.head())
print("\nDataset Summary:")
print(data.describe())

fraud = data[data['Class'] == 1]
valid = data[data['Class'] == 0]

outlierFraction = len(fraud) / float(len(valid))
print(f"\nFraction of fraudulent transactions: {outlierFraction:.6f}")
print(f'Fraud Cases: {len(fraud)}')
print(f'Valid Transactions: {len(valid)}')

print("\nAmount details of fraudulent transactions:")
print(fraud.Amount.describe())

print("\nAmount details of valid transactions:")
print(valid.Amount.describe())

X = data.drop(['Class'], axis=1)
Y = data['Class']

data.dropna(subset=['Class'], inplace=True)

print(f"\nFeature shape: {X.shape}")
print(f"Target shape: {Y.shape}")

xData = X.values
yData = Y.values

xTrain, xTest, yTrain, yTest = train_test_split(
    xData, yData, test_size=0.2, random_state=42, stratify=yData
)

logreg = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
logreg.fit(xTrain, yTrain)

yPred = logreg.predict(xTest)


accuracy = accuracy_score(yTest, yPred)
precision = precision_score(yTest, yPred)
recall = recall_score(yTest, yPred)
f1 = f1_score(yTest, yPred)
mcc = matthews_corrcoef(yTest, yPred)

print("\nModel Evaluation Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"Matthews Correlation Coefficient: {mcc:.4f}")


results = pd.DataFrame({
    "Actual": ["Fraud" if val == 1 else "Normal" for val in yTest],
    "Predicted": ["Fraud" if val == 1 else "Normal" for val in yPred]
})

print("\nSample Predictions (first 20 rows):")
print(results.head(20))

results.to_csv("fraud_predictions_logreg.csv", index=False)
print("\nFull predictions saved to 'fraud_predictions_logreg.csv'")

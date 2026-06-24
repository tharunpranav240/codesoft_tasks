import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
df = pd.read_csv("D:\python\Churn_Modelling.csv")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())
df.drop(
    columns=[
        'RowNumber',
        'CustomerId',
        'Surname'
    ],
    inplace=True
)
print("\nMissing Values:")
print(df.isnull().sum())
le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])
df = pd.get_dummies(
    df,
    columns=['Geography'],
    drop_first=True
)
plt.figure(figsize=(6,4))
sns.countplot(
    x=df['Exited']
)
plt.title("Customer Churn Distribution")
plt.xlabel("Exited")
plt.ylabel("Count")
plt.show()
X = df.drop(
    'Exited',
    axis=1
)
y = df['Exited']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(
    X_train,
    y_train
)
y_pred = model.predict(X_test)
accuracy = accuracy_score(
    y_test,
    y_pred
)
print("\nAccuracy:")
print(round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(
    classification_report(
        y_test,
        y_pred
    )
)
cm = confusion_matrix(
    y_test,
    y_pred
)
plt.figure(figsize=(6,4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})
importance = importance.sort_values(
    by='Importance',
    ascending=False
)
print("\nTop Important Features:\n")
print(importance.head(10))
sample_customer = X.iloc[[0]]
prediction = model.predict(
    sample_customer
)
if prediction[0] == 1:
    print("\nPrediction: Customer Will Leave")
else:
    print("\nPrediction: Customer Will Stay")

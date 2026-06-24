import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
train_df = pd.read_csv("fraudTrain.csv")
test_df = pd.read_csv("fraudTest.csv")
print("Train Shape:", train_df.shape)
print("Test Shape:", test_df.shape)
drop_cols = [
    'Unnamed: 0',
    'trans_date_trans_time',
    'cc_num',
    'first',
    'last',
    'street',
    'city',
    'state',
    'zip',
    'dob',
    'trans_num'
]
train_df.drop(columns=drop_cols, inplace=True, errors='ignore')
test_df.drop(columns=drop_cols, inplace=True, errors='ignore')
categorical_cols = train_df.select_dtypes(include=['object','string']).columns
for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([
        train_df[col],
        test_df[col]
    ])
    le.fit(combined.astype(str))
    train_df[col] = le.transform(
        train_df[col].astype(str)
    )
    test_df[col] = le.transform(
        test_df[col].astype(str)
    )
X_train = train_df.drop(
    'is_fraud',
    axis=1
)
y_train = train_df['is_fraud']
X_test = test_df.drop(
    'is_fraud',
    axis=1
)
y_test = test_df['is_fraud']
plt.figure(figsize=(6,4))
sns.countplot(
    x=y_train
)
plt.title("Fraud Distribution")
plt.xlabel("0 = Legitimate, 1 = Fraud")
plt.ylabel("Count")
plt.show()
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(
    X_train,
    y_train
)
y_pred = model.predict(
    X_test
)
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
    'Feature': X_train.columns,
    'Importance': model.feature_importances_
})
importance = importance.sort_values(
    by='Importance',
    ascending=False
)
print("\nTop 10 Important Features:\n")
print(importance.head(10))
prediction = model.predict(sample)
if prediction[0] == 1:
    print("\nPrediction: Fraud Transaction")
else:
    print("\nPrediction: Legitimate Transaction")

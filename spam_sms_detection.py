import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
df = pd.read_csv(r"D:\python\spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
print("\nDataset Shape:")
print(df.shape)
print("\nFirst 5 Rows:")
print(df.head())
df.drop_duplicates(inplace=True)
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})
print("\nMissing Values:")
print(df.isnull().sum())

plt.figure(figsize=(6,4))

sns.countplot(
    x=df['label']
)

plt.xticks(
    [0,1],
    ['Ham','Spam']
)
plt.title("Spam vs Ham Messages")
plt.show()
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)
X = tfidf.fit_transform(df['message'])
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = MultinomialNB()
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
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred
))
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
joblib.dump(
    model,
    "spam_model.pkl"
)
joblib.dump(
    tfidf,
    "vectorizer.pkl"
)
print("\nModel Saved Successfully!")
sample_message = [
    "Congratulations! You won a free iPhone. Click now."
]
sample_vector = tfidf.transform(
    sample_message
)
prediction = model.predict(
    sample_vector
)
if prediction[0] == 1:
    print("\nPrediction: SPAM")
else:
    print("\nPrediction: HAM")

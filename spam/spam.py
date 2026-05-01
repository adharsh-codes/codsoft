
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("spam.csv", encoding='latin-1')

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

nb = MultinomialNB()
nb.fit(X_train, y_train)

y_pred_nb = nb.predict(X_test)

print("\n--- Naive Bayes ---")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

lr = LogisticRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

print("\n--- Model Comparison ---")
print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

msg = ["Congratulations! You won a free ticket. Call now!"]

msg_vector = vectorizer.transform(msg)
prediction = nb.predict(msg_vector)

print("\n--- Custom Test ---")
if prediction[0] == 1:
    print("Spam Message")
else:
    print("Not Spam")
    
test_msgs = [
    "WINNER!! You have won a FREE lottery prize!!!",
    "URGENT! Claim your cash reward now",
    "Hey, what are you doing?",
    "Let's go to college tomorrow"
]

for msg in test_msgs:
    msg_vector = vectorizer.transform([msg])
    pred = nb.predict(msg_vector)[0]

    print(msg, "->", "Spam" if pred == 1 else "Not Spam")
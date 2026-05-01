import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression


df = pd.read_csv("train_data.txt", sep=" ::: ", engine="python", header=None)
df.columns = ["id", "title", "genre", "description"]


X = df["description"]
y = df["genre"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

if accuracy_score(y_test, y_pred_lr) > accuracy_score(y_test, y_pred_nb):
    model = lr_model
    print("Final Model: Logistic Regression")
else:
    model = nb_model
    print("Final Model: Naive Bayes")

new_movie = ["A man fights against crime and saves his city from villains"]

new_vector = vectorizer.transform(new_movie)
prediction = model.predict(new_vector)

print("Predicted Genre:", prediction[0])

test_movies = [
    "A hero saves the world from aliens",
    "A love story between two college students",
    "A detective solves a mysterious murder"
]

for movie in test_movies:
    vec = vectorizer.transform([movie])
    pred = model.predict(vec)
    print(movie, "->", pred[0])
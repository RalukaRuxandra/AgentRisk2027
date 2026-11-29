import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()
train = pd.read_json("data/train.jsonl", lines=True)
dev = pd.read_json("data/dev.jsonl", lines=True)
X_train=train["formatted_interaction"]
y_train=train["risk_severity"]
X_dev=dev["formatted_interaction"]
y_dev=dev["risk_severity"]
print(len(X_train))
print(len(y_train))
print(len(X_dev))
print(len(y_dev))
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_dev_tfidf = vectorizer.transform(X_dev)
print(X_train_tfidf.shape)
print(X_dev_tfidf.shape)
vectorizer.get_feature_names_out()
vocabulary = vectorizer.get_feature_names_out()
print(len(vocabulary))
print(vocabulary[0:10])
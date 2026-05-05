import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_csv = os.path.join(PROJECT_ROOT, "data_raw", "comments", "venice_comments.csv")
output_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "tfidf_keywords.csv")

os.makedirs(os.path.dirname(output_csv), exist_ok=True)

df = pd.read_csv(input_csv)
texts = df["comment"].fillna("").tolist()

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=80
)

tfidf_matrix = vectorizer.fit_transform(texts)
feature_names = vectorizer.get_feature_names_out()
scores = tfidf_matrix.sum(axis=0).A1

keyword_df = pd.DataFrame({
    "keyword": feature_names,
    "score": scores
}).sort_values(by="score", ascending=False)

keyword_df.to_csv(output_csv, index=False)

print(keyword_df.head(30))
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
chart_dir = os.path.join(PROJECT_ROOT, "visualisations", "charts")
os.makedirs(chart_dir, exist_ok=True)

# TF-IDF chart
tfidf_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "tfidf_keywords.csv")
tfidf_df = pd.read_csv(tfidf_csv).head(20)

plt.figure(figsize=(10, 7))
sns.barplot(data=tfidf_df, x="score", y="keyword")
plt.title("Top TF-IDF Keywords in Venice Text Dataset")
plt.xlabel("TF-IDF Score")
plt.ylabel("Keyword")
plt.tight_layout()
plt.savefig(os.path.join(chart_dir, "tfidf_keywords.png"), dpi=300)
plt.close()

# CLIP label distribution
clip_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "clip_image_labels.csv")
clip_df = pd.read_csv(clip_csv)

label_df = clip_df["best_label"].value_counts().reset_index()
label_df.columns = ["label", "count"]

plt.figure(figsize=(10, 7))
sns.barplot(data=label_df, x="count", y="label")
plt.title("CLIP Atmospheric Label Distribution")
plt.xlabel("Image Count")
plt.ylabel("Atmospheric Label")
plt.tight_layout()
plt.savefig(os.path.join(chart_dir, "clip_label_distribution.png"), dpi=300)
plt.close()

# CLIP score distribution
plt.figure(figsize=(10, 6))
sns.histplot(clip_df["best_score"], bins=20, kde=True)
plt.title("CLIP Best Score Distribution")
plt.xlabel("Best Similarity Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(chart_dir, "clip_score_distribution.png"), dpi=300)
plt.close()

print("Charts generated.")
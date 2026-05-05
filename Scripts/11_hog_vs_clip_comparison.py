import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2gray
from skimage.transform import resize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clip_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "clip_image_labels.csv")
output_dir = os.path.join(PROJECT_ROOT, "visualisations", "charts")
os.makedirs(output_dir, exist_ok=True)

clip_df = pd.read_csv(clip_csv)

sample_df = clip_df.sample(min(120, len(clip_df)), random_state=42).reset_index(drop=True)

hog_features = []
labels = []

for _, row in sample_df.iterrows():
    path = row["filepath"]

    try:
        img = Image.open(path).convert("RGB")
        img = np.array(img)
        img = resize(img, (128, 128), anti_aliasing=True)
        gray = rgb2gray(img)

        feature = hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            feature_vector=True
        )

        hog_features.append(feature)
        labels.append(row["best_label"])

    except Exception as e:
        print("Skipping image:", path, e)

hog_features = np.array(hog_features)

scaler = StandardScaler()
hog_scaled = scaler.fit_transform(hog_features)

pca = PCA(n_components=2)
hog_2d = pca.fit_transform(hog_scaled)

plot_df = pd.DataFrame({
    "x": hog_2d[:, 0],
    "y": hog_2d[:, 1],
    "label": labels
})

plt.figure(figsize=(10, 8))

for label in plot_df["label"].unique():
    sub = plot_df[plot_df["label"] == label]
    plt.scatter(sub["x"], sub["y"], label=label, alpha=0.7, s=35)

plt.title("HOG Structural Feature Projection by CLIP Atmospheric Labels")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(fontsize=7)
plt.tight_layout()

output_path = os.path.join(output_dir, "hog_pca_by_clip_labels.png")
plt.savefig(output_path, dpi=300)
plt.close()

comparison_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "vectorisation_comparison.csv")

comparison = pd.DataFrame([
    {
        "method": "HOG",
        "data_type": "image",
        "what_it_captures": "Edges, outlines, facade rhythm, structural geometry",
        "strength": "Useful for reading architectural structure and repeated arcade patterns",
        "limitation": "Does not understand atmosphere, meaning, sacredness, tourism, or reflection",
        "role_in_project": "Used as a comparison method for structural image vectorisation"
    },
    {
        "method": "CLIP",
        "data_type": "image and text",
        "what_it_captures": "Semantic relation between image and atmospheric text prompts",
        "strength": "Useful for classifying images into sacred, touristic, floating, echoing, and golden atmospheres",
        "limitation": "Less precise for exact architectural component detection",
        "role_in_project": "Selected as the main image-text classification model for fragment generation"
    }
])

comparison.to_csv(comparison_csv, index=False, encoding="utf-8-sig")

print("Saved HOG comparison chart:")
print(output_path)
print("Saved comparison table:")
print(comparison_csv)
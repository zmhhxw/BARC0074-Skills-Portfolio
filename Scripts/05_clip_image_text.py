import os
import torch
import clip
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image_roots = [
    os.path.join(PROJECT_ROOT, "data_raw", "images_bing"),
    os.path.join(PROJECT_ROOT, "data_raw", "video_frames")
]

output_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "clip_image_labels.csv")
os.makedirs(os.path.dirname(output_csv), exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model, preprocess = clip.load("ViT-B/32", device=device)

prompts = [
    "sacred atmosphere in Venice",
    "touristic crowd in a public square",
    "floating water reflection",
    "echoing arcade architecture",
    "fragmented architectural memory",
    "golden light on a basilica facade",
    "urban performance in a historical square"
]

text_tokens = clip.tokenize(prompts).to(device)

image_paths = []

for root in image_roots:
    for dirpath, dirnames, filenames in os.walk(root):
        for filename in filenames:
            if filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                image_paths.append(os.path.join(dirpath, filename))

print(f"Found {len(image_paths)} images.")

results = []

with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    for image_path in tqdm(image_paths):
        try:
            image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

            image_features = model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            values = similarity[0].cpu().numpy()

            best_index = values.argmax()

            row = {
                "filename": os.path.basename(image_path),
                "filepath": image_path,
                "best_label": prompts[best_index],
                "best_score": float(values[best_index])
            }

            for prompt, value in zip(prompts, values):
                row[prompt] = float(value)

            results.append(row)

        except Exception as e:
            print("Error:", image_path, e)

df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)

print(df.head())
print(f"Saved to {output_csv}")
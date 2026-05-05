import os
import pandas as pd
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clip_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "clip_image_labels.csv")
tfidf_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "tfidf_keywords.csv")
audio_csv = os.path.join(PROJECT_ROOT, "data_processed", "audio_features", "audio_features.csv")

output_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "fragment_rules.csv")
os.makedirs(os.path.dirname(output_csv), exist_ok=True)

clip_df = pd.read_csv(clip_csv)
tfidf_df = pd.read_csv(tfidf_csv)
audio_df = pd.read_csv(audio_csv)

top_keywords = tfidf_df["keyword"].head(20).tolist()
labels = clip_df["best_label"].tolist()

fragment_count = 50
rules = []

for i in range(fragment_count):
    label = random.choice(labels)
    keyword = random.choice(top_keywords)

    audio_index = int(i / fragment_count * len(audio_df))
    audio_row = audio_df.iloc[audio_index]

    amplitude = float(audio_row["amplitude_norm"])
    brightness = float(audio_row["brightness_norm"])

    if "sacred" in label:
        shape_type = "tower"
        height = 4 + brightness * 8
        width = 0.8
        density = 0.4

    elif "touristic" in label:
        shape_type = "cluster"
        height = 1 + brightness * 3
        width = 1.0
        density = 1.0

    elif "floating" in label:
        shape_type = "floating_plane"
        height = 0.5 + brightness * 2
        width = 3.0
        density = 0.5

    elif "arcade" in label:
        shape_type = "arch"
        height = 3 + brightness * 4
        width = 1.5
        density = 0.8

    elif "fragmented" in label:
        shape_type = "broken_block"
        height = 1 + brightness * 4
        width = 1.2
        density = 0.9

    elif "golden" in label:
        shape_type = "facade_panel"
        height = 2 + brightness * 5
        width = 2.0
        density = 0.6

    else:
        shape_type = "block"
        height = 1 + brightness * 3
        width = 1.0
        density = 0.5

    spread = 4 + amplitude * 15
    rotation_speed = 0.2 + amplitude * 2
    vertical_motion = 0.5 + brightness * 3

    rules.append({
        "fragment_id": i,
        "label": label,
        "keyword": keyword,
        "shape_type": shape_type,
        "height": height,
        "width": width,
        "density": density,
        "spread": spread,
        "rotation_speed": rotation_speed,
        "vertical_motion": vertical_motion,
        "amplitude": amplitude,
        "brightness": brightness
    })

rules_df = pd.DataFrame(rules)
rules_df.to_csv(output_csv, index=False)

print(rules_df.head())
print(f"Saved fragment rules to {output_csv}")
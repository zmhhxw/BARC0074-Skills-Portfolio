import os
import pandas as pd
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clip_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "clip_image_labels.csv")
tfidf_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "tfidf_keywords.csv")
audio_csv = os.path.join(PROJECT_ROOT, "data_processed", "audio_features", "audio_features.csv")
api_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "api_spatial_rules.csv")

output_csv = os.path.join(PROJECT_ROOT, "data_processed", "csv", "fragment_rules.csv")

clip_df = pd.read_csv(clip_csv)
tfidf_df = pd.read_csv(tfidf_csv)
audio_df = pd.read_csv(audio_csv)
api_df = pd.read_csv(api_csv)

labels = clip_df["best_label"].tolist()
top_keywords = tfidf_df["keyword"].head(30).tolist()

fragment_count = 80
rules = []

for i in range(fragment_count):
    api_rule = api_df.iloc[i % len(api_df)]

    label = random.choice(labels)
    keyword = api_rule.get("keyword", random.choice(top_keywords))
    shape_type = api_rule.get("fragment_type", "block")

    height_factor = float(api_rule.get("height_factor", 1.0))
    spread_factor = float(api_rule.get("spread_factor", 1.0))
    motion_factor = float(api_rule.get("motion_factor", 1.0))

    audio_index = int(i / fragment_count * len(audio_df))
    audio_row = audio_df.iloc[audio_index]

    amplitude = float(audio_row["amplitude_norm"])
    brightness = float(audio_row["brightness_norm"])

    if shape_type == "tower":
        height = (4 + brightness * 8) * height_factor
        width = 0.8

    elif shape_type == "arch":
        height = (3 + brightness * 4) * height_factor
        width = 1.8

    elif shape_type == "floating_plane":
        height = (0.4 + brightness * 2) * height_factor
        width = 3.5

    elif shape_type == "cluster":
        height = (1 + brightness * 3) * height_factor
        width = 1.0

    elif shape_type == "broken_block":
        height = (1 + brightness * 4) * height_factor
        width = 1.2

    elif shape_type == "facade_panel":
        height = (2 + brightness * 5) * height_factor
        width = 2.2

    else:
        shape_type = "block"
        height = (1 + brightness * 3) * height_factor
        width = 1.0

    spread = (4 + amplitude * 15) * spread_factor
    rotation_speed = (0.2 + amplitude * 2) * motion_factor
    vertical_motion = (0.5 + brightness * 3) * motion_factor

    rules.append({
        "fragment_id": i,
        "label": label,
        "keyword": keyword,
        "api_spatial_operation": api_rule.get("spatial_operation", ""),
        "api_design_reason": api_rule.get("design_reason", ""),
        "shape_type": shape_type,
        "height": height,
        "width": width,
        "density": random.uniform(0.4, 1.0),
        "spread": spread,
        "rotation_speed": rotation_speed,
        "vertical_motion": vertical_motion,
        "amplitude": amplitude,
        "brightness": brightness
    })

rules_df = pd.DataFrame(rules)
rules_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

print("Updated fragment rules with API saved:")
print(output_csv)
print(rules_df.head())
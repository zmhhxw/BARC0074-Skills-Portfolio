import os
import pandas as pd
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_path = os.path.join(PROJECT_ROOT, "data_raw", "comments", "venice_comments.csv")
os.makedirs(os.path.dirname(output_path), exist_ok=True)

subjects = [
    "St Mark's Square",
    "the basilica",
    "the arcade",
    "the water reflection",
    "the evening crowd",
    "the bell tower",
    "the stone pavement",
    "the golden facade",
    "the tourist route",
    "the narrow passage"
]

atmospheres = [
    "sacred",
    "crowded",
    "dreamlike",
    "floating",
    "noisy",
    "quiet",
    "golden",
    "historical",
    "commercial",
    "mysterious",
    "echoing",
    "fragmented"
]

actions = [
    "feels like a stage between water and architecture",
    "is filled with echoes and footsteps",
    "becomes almost unreal under the light",
    "is overwhelmed by tourists and movement",
    "turns into a floating image at night",
    "connects memory, sound and reflection",
    "makes the city feel both sacred and commercial",
    "creates a strange mixture of beauty and pressure",
    "seems to dissolve into water and sound",
    "feels like an architectural performance"
]

comments = []

for i in range(260):
    subject = random.choice(subjects)
    atmosphere = random.choice(atmospheres)
    action = random.choice(actions)

    comment = f"{subject} feels {atmosphere} and {action}."
    comments.append({
        "id": i + 1,
        "source": "synthetic_api_style_dataset",
        "comment": comment
    })

df = pd.DataFrame(comments)
df.to_csv(output_path, index=False)

print(f"Saved {len(df)} comments to {output_path}")
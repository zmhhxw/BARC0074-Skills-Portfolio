import os
import librosa
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

audio_path = os.path.join(PROJECT_ROOT, "data_raw", "audio", "venice_sound.mp3")
output_csv = os.path.join(PROJECT_ROOT, "data_processed", "audio_features", "audio_features.csv")

os.makedirs(os.path.dirname(output_csv), exist_ok=True)

if not os.path.exists(audio_path):
    raise FileNotFoundError("Please place venice_sound.mp3 in data_raw/audio/")

y, sr = librosa.load(audio_path, sr=None)

hop_length = 512

rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
times = librosa.frames_to_time(range(len(rms)), sr=sr, hop_length=hop_length)

df = pd.DataFrame({
    "time": times,
    "amplitude": rms,
    "brightness": centroid
})

df["amplitude_norm"] = (df["amplitude"] - df["amplitude"].min()) / (df["amplitude"].max() - df["amplitude"].min())
df["brightness_norm"] = (df["brightness"] - df["brightness"].min()) / (df["brightness"].max() - df["brightness"].min())

df.to_csv(output_csv, index=False)

print(df.head())
print(f"Saved audio features to {output_csv}")
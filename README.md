# Venice Recreation Project

## Project Title
Recreation of Venice: A Data-Driven Fragmented Square

## Overview
This project reconstructs Venice through image, text, video and sound data. It uses automated image crawling, video keyframe extraction, TF-IDF text analysis, CLIP image-text classification, API-generated spatial rules, TouchDesigner audio signal testing, and Blender Python fragment generation.

The final outcome is a one-minute multi-camera animation showing Venice as a fragmented architectural square reconstructed through data.

## Dataset
1. Web image dataset: automatically crawled Venice / St Mark's Square images.
2. Video frame dataset: keyframes extracted from a Venice walking video.
3. Text dataset: Venice atmospheric comments and descriptions.
4. Audio dataset: Venice sound / music file for motion analysis.

## Workflow
1. `01_auto_crawl_images.py` collects Venice-related web images.
2. `02_extract_video_frames.py` extracts video keyframes.
3. `03_make_text_dataset.py` creates the text dataset.
4. `04_text_tfidf.py` extracts TF-IDF keywords.
5. `05_clip_image_text.py` classifies images using CLIP.
6. `06_visualise_results.py` creates TF-IDF and CLIP charts.
7. `07_audio_analysis.py` extracts audio amplitude and brightness features.
8. `09_api_spatial_rules.py` generates spatial design rules through API interaction.
9. `10_generate_fragment_rules_with_api.py` combines API rules, CLIP labels and audio features into `fragment_rules.csv`.
10. `11_hog_vs_clip_comparison.py` compares HOG and CLIP vectorisation.
11. The Blender script reads `fragment_rules.csv` and generates architectural fragments.
12. The TouchDesigner file tests the real-time audio intensity logic.

## Main Outputs
- `data_processed/csv/tfidf_keywords.csv`
- `data_processed/csv/clip_image_labels.csv`
- `data_processed/csv/api_spatial_rules.csv`
- `data_processed/csv/api_spatial_rules_raw.json`
- `data_processed/csv/fragment_rules.csv`
- `data_processed/csv/vectorisation_comparison.csv`
- `data_processed/audio_features/audio_features.csv`
- `visualisations/charts/*.png`
- `blender/venice_fragments.blend`
- `TouchDesigner/audio_reactive_test.toe`
- `final_animation/venice_recreation_1min.mp4`

## Software and Tools
- Python / PyCharm
- OpenAI API
- OpenAI CLIP
- scikit-learn
- scikit-image
- OpenCV
- librosa
- Matplotlib
- Seaborn
- Blender
- TouchDesigner

## Credits and Attribution
This project uses Python libraries, OpenAI CLIP, OpenAI API, Blender Python and TouchDesigner. External media sources, generated datasets and AI-assisted workflow development are credited in the final report.

ChatGPT was used to support workflow planning, code debugging, project structuring and report writing.
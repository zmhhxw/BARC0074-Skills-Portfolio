import os
from icrawler.builtin import BingImageCrawler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

queries = {
    "st_marks_square_venice": 80,
    "st_marks_basilica_venice": 80,
    "venice_arcade_reflection": 60,
    "venice_crowd_tourism": 60,
    "venice_water_reflection_night": 60
}

output_base = os.path.join(PROJECT_ROOT, "data_raw", "images_bing")
os.makedirs(output_base, exist_ok=True)

for query, max_num in queries.items():
    folder = os.path.join(output_base, query.replace(" ", "_"))
    os.makedirs(folder, exist_ok=True)

    crawler = BingImageCrawler(storage={"root_dir": folder})
    crawler.crawl(
        keyword=query,
        max_num=max_num,
        file_idx_offset=0
    )

print("Image crawling finished.")
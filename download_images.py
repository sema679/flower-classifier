import random
import shutil
import requests
from pathlib import Path
from ddgs import DDGS
import time

PROJECT_DIR = Path(__file__).absolute().parent
DATASET_DIR = PROJECT_DIR / "dataset"

def download_and_split(query, class_name, limit=50):
    print(f"Скачиваем картинки для: {class_name}...")
    
    valid_images = []
    try:
        # Используем новую библиотеку ddgs
        results = DDGS().images(query, max_results=limit + 10) 
        
        for res in results:
            if len(valid_images) >= limit:
                break
                
            img_url = res.get('image')
            if not img_url: continue
            try:
                r = requests.get(img_url, timeout=3)
                if r.status_code == 200:
                    valid_images.append(r.content)
            except:
                continue
    except Exception as e:
        print(f"Ошибка при скачивании: {e}")
            
    print(f"Успешно скачано {len(valid_images)} картинок для {class_name}.")
    random.shuffle(valid_images)
    
    # Делим: 30 в train, 10 в val, 10 в test
    train = valid_images[:30]
    val = valid_images[30:40]
    test = valid_images[40:50]
    
    def save_imgs(imgs, split):
        folder = DATASET_DIR / split / class_name
        folder.mkdir(parents=True, exist_ok=True)
        for i, img_bytes in enumerate(imgs):
            with open(folder / f"{class_name}_{split}_{i}.jpg", "wb") as f:
                f.write(img_bytes)
                
    save_imgs(train, "train")
    save_imgs(val, "val")
    save_imgs(test, "test")
    print(f"Класс {class_name} разложен по папкам!")

if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        for cls in ["chair", "mug"]:
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)
            
    download_and_split("office chair", "chair") 
    time.sleep(3) # Пауза, чтобы нас не забанили
    download_and_split("coffee mug", "mug")
    
    print("ГОТОВО! Теперь можно запускать train_flowers.py")
from PIL import Image, ImageEnhance
from pathlib import Path

# Укажите папку, где лежат исходные фото
SOURCE_DIR = Path("dataset/train/mug") 

# Берем первые 5 фото
images_to_process = list(SOURCE_DIR.glob("*.jpg"))[:5]

if not images_to_process:
    print("В папке нет JPG картинок!")
else:
    for img_path in images_to_process:
        try:
            # Открываем картинку
            img = Image.open(img_path)
            
            # ВОТ ГЛАВНАЯ ИСПРАВЛЕННАЯ СТРОЧКА:
            # Конвертируем в RGB, чтобы JPEG мог её сохранить
            img = img.convert("RGB")
            
            # 1. Оригинал
            img.save(SOURCE_DIR / f"{img_path.stem}_1.jpg")
            
            # 2. Отражение по горизонтали
            img.transpose(Image.FLIP_LEFT_RIGHT).save(SOURCE_DIR / f"{img_path.stem}_2.jpg")
            
            # 3. Поворот на 15 градусов
            img.rotate(15).save(SOURCE_DIR / f"{img_path.stem}_3.jpg")
            
            # 4. Изменение яркости (темнее)
            enhancer = ImageEnhance.Brightness(img)
            enhancer.enhance(0.7).save(SOURCE_DIR / f"{img_path.stem}_4.jpg")
            
            # 5. Изменение контраста
            enhancer = ImageEnhance.Contrast(img)
            enhancer.enhance(1.5).save(SOURCE_DIR / f"{img_path.stem}_5.jpg")
            
        except Exception as e:
            print(f"Пропущена картинка {img_path.name} из-за ошибки: {e}")

    print("Готово! Скрипт отработал.")
import json
from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers


# Настройки
project_dir = Path(__file__).absolute().parent
data_dir = project_dir / "dataset"
image_size = (96, 96)
batch_size = 16
epochs = 25  # Увеличили количество эпох с 10 до 25
keras.utils.set_random_seed(42)

# Загружаем готовые папки. Keras берёт названия классов из train.
train_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "train"),
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
)
class_names = train_ds.class_names
if len(class_names) < 2:
    raise SystemExit("В dataset/train нужны как минимум две папки классов.")

# В val используем тот же порядок классов, что и в train.
val_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "val"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
    shuffle=False,
)

# Улучшенная CNN с аугментацией для маленького датасета
model = keras.Sequential([
    keras.Input(shape=(*image_size, 3)),
    layers.Rescaling(1 / 255),
    
    # --- АУГМЕНТАЦИЯ ДАННЫХ ---
    # Помогает сети не запоминать картинки наизусть, а искать общие признаки
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    # ---------------------------

    # Блок извлечения признаков (сделали чуть глубже)
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(), # Добавили еще один пулинг
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.GlobalAveragePooling2D(),
    
    # Защита от переобучения (Dropout)
    layers.Dropout(0.3),
    
    layers.Dense(len(class_names), activation="softmax"),
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# Обучаем на 25 эпохах
model.fit(train_ds, validation_data=val_ds, epochs=epochs)

# Сохраняем модель и порядок классов для веб-сервиса.
model.save(project_dir / "model.keras")
(project_dir / "classes.json").write_text(json.dumps(class_names, ensure_ascii=False), encoding="utf-8")
print("Модель сохранена в model.keras, классы — в classes.json.")

# После обучения загружаем test с тем же размером фото и порядком классов.
test_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "test"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,
)
# evaluate() считает метрики на test без обновления весов.
metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
print(f"Тестовая accuracy: {metrics['accuracy']:.1%}")
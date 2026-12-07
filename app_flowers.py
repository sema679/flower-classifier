import json
from pathlib import Path

import tensorflow as tf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from tensorflow import keras


ROOT = Path(__file__).absolute().parent
MODEL_PATH = ROOT / "model.keras"
CLASSES_PATH = ROOT / "classes.json"
LABELS = {"chair": "Стул", "mug": "Кружка"}

if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    raise SystemExit("Сначала обучите модель через train_flowers.py.")

model = keras.models.load_model(MODEL_PATH, compile=False)
class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
# Вход CNN имеет форму (число фото, высота, ширина, число каналов).
# Для изменения размера нужны только высота и ширина.
_, height, width, _ = model.input_shape
app = FastAPI(title="Классификация изображений")


@app.get("/")
def home():
    return FileResponse(ROOT / "templates" / "flowers_index.html", media_type="text/html")


@app.post("/predict")
async def predict(request: Request):
    photo = await request.body()
    try:
        image = tf.io.decode_image(photo, channels=3, expand_animations=False)
    except tf.errors.InvalidArgumentError as error:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.") from error

    # Масштабируем до размера, на котором обучалась CNN. Яркости нормализует Rescaling.
    image = tf.image.resize(image, (height, width), method="bilinear")
    # Добавляем ось батча, чтобы подать в CNN пакет из одного фото.
    batch = tf.expand_dims(image, axis=0)
    predictions = model.predict(batch, verbose=0)
    # Каждая строка содержит оценки классов для одного фото. В батче одно фото.
    scores = predictions[0]
    # Индекс максимальной оценки совпадает с номером класса.
    predicted_class = int(scores.argmax())
    class_name = class_names[predicted_class]
    return {"class": class_name, "label": LABELS.get(class_name, class_name)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

import os
import tensorflow as tf
from tensorflow.keras import layers, models

DATA_DIR = "dataset"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

def main():
    missing = [c for c in CLASSES if not os.path.isdir(os.path.join(DATA_DIR, c))]
    if missing:
        raise SystemExit("Missing dataset folders: " + ", ".join(missing) + ". See README.md.")
    train = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="training", seed=42,
        image_size=(224, 224), batch_size=32, class_names=CLASSES)
    val = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="validation", seed=42,
        image_size=(224, 224), batch_size=32, class_names=CLASSES)
    auto = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000).prefetch(auto)
    val = val.cache().prefetch(auto)
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
        layers.RandomZoom(0.10)])
    model = models.Sequential([
        layers.Input((224, 224, 3)), augment, layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(), layers.Dropout(0.3),
        layers.Dense(128, activation="relu"), layers.Dense(6, activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(train, validation_data=val, epochs=12)
    os.makedirs("models", exist_ok=True)
    model.save("models/waste_model.keras")
    print("Saved trained model to models/waste_model.keras")

if __name__ == "__main__":
    main()

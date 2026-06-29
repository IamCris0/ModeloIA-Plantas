"""
Script de entrenamiento para el modelo de clasificación de imágenes.
"""

import sys
import os
from pathlib import Path
import json

# Asegurar que el directorio raíz esté en el PYTHONPATH 
# para poder ejecutar como: python src/train.py
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

import tensorflow as tf
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
from src.config import (
    TRAIN_DATA_DIR,
    VALID_DATA_DIR,
    BEST_MODEL_PATH, 
    CLASSES_JSON_PATH, 
    REPORTS_DIR,
    IMAGE_SIZE, 
    IMAGE_CHANNELS, 
    BATCH_SIZE, 
    EPOCHS, 
    LEARNING_RATE
)

def create_datasets():
    """
    Carga los datos de entrenamiento y validación desde sus respectivas carpetas.
    """
    if not os.path.exists(TRAIN_DATA_DIR) or not any(os.scandir(TRAIN_DATA_DIR)):
        raise FileNotFoundError(
            f"El directorio {TRAIN_DATA_DIR} no existe o está vacío. "
            "Por favor, coloca tus carpetas de clases con imágenes de entrenamiento allí."
        )
    if not os.path.exists(VALID_DATA_DIR) or not any(os.scandir(VALID_DATA_DIR)):
        raise FileNotFoundError(
            f"El directorio {VALID_DATA_DIR} no existe o está vacío. "
            "Por favor, coloca tus carpetas de clases con imágenes de validación allí."
        )

    print(f"Cargando datos de entrenamiento desde: {TRAIN_DATA_DIR}")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DATA_DIR,
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    
    print(f"Cargando datos de validación desde: {VALID_DATA_DIR}")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VALID_DATA_DIR,
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    print(f"Clases detectadas: {class_names}")

    # Optimización de carga de datos en memoria
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds, class_names

def get_data_augmentation():
    """
    Retorna un modelo secuencial de aumento de datos.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
    ])

def build_model(num_classes):
    """
    Construye el modelo usando Transfer Learning con MobileNetV2.
    """
    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS))
    
    # Aplicar Data Augmentation
    x = get_data_augmentation()(inputs)
    
    # Preprocesamiento específico para MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Modelo base MobileNetV2 (pesos de ImageNet, sin capa superior)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS),
        include_top=False,
        weights='imagenet'
    )
    # Congelar el modelo base
    base_model.trainable = False
    
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    
    # Capa de salida
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    return model

def plot_and_save_history(history):
    """
    Genera y guarda las gráficas de accuracy y loss en la carpeta reports/.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    
    # Gráfica de Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    # Gráfica de Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')

    # Guardar en reports/
    plot_path = REPORTS_DIR / "training_history.png"
    plt.savefig(plot_path)
    print(f"Gráficas de entrenamiento guardadas en: {plot_path}")
    plt.close()

def main():
    print("=== INICIANDO PROCESO DE ENTRENAMIENTO ===")
    
    # 1. Cargar datos
    try:
        train_ds, val_ds, class_names = create_datasets()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        return

    num_classes = len(class_names)
    if num_classes < 2:
        print("\n[ERROR] Se necesitan al menos 2 clases para entrenar. Asegúrate de tener al menos 2 subcarpetas en data/raw.")
        return

    # Guardar nombres de clases
    with open(CLASSES_JSON_PATH, 'w') as f:
        json.dump(class_names, f)

    # 2. Construir el modelo
    model = build_model(num_classes)
    model.summary()

    # 3. Callbacks (Guardar el mejor modelo y Early Stopping)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
    ]

    # 4. Entrenar el modelo
    print(f"\nEntrenando modelo por {EPOCHS} épocas con tamaño de lote {BATCH_SIZE}...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # 5. Guardar gráficas
    plot_and_save_history(history)

    # 6. Resumen final
    print("\n=== RESUMEN FINAL DEL ENTRENAMIENTO ===")
    val_acc = max(history.history['val_accuracy'])
    val_loss = min(history.history['val_loss'])
    print(f"- Mejor precisión de validación (Accuracy): {val_acc:.4f}")
    print(f"- Menor pérdida de validación (Loss): {val_loss:.4f}")
    print(f"- Mejor modelo guardado en: {BEST_MODEL_PATH}")
    print("=======================================")

if __name__ == "__main__":
    main()

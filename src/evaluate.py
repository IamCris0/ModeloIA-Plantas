"""
Script de evaluación para el modelo.
Carga el modelo entrenado y evalúa su rendimiento en el conjunto de validación.
"""

import sys
import os
import json
from pathlib import Path

# Asegurar que el directorio raíz esté en el PYTHONPATH 
# para poder ejecutar como: python src/evaluate.py
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

import tensorflow as tf
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from src.config import (
    VALID_DATA_DIR, 
    BEST_MODEL_PATH, 
    CLASSES_JSON_PATH,
    REPORTS_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    LEARNING_RATE
)

def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Genera y guarda una gráfica de la matriz de confusión.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.title('Matriz de Confusión')
    plt.savefig(REPORTS_DIR / "confusion_matrix.png")
    plt.close()

def load_validation_data():
    """
    Carga el dataset de validación directamente de su carpeta.
    """
    if not os.path.exists(VALID_DATA_DIR) or not any(os.scandir(VALID_DATA_DIR)):
        raise FileNotFoundError(
            f"El directorio {VALID_DATA_DIR} no existe o está vacío."
        )

    print(f"Cargando datos de validación desde: {VALID_DATA_DIR}")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VALID_DATA_DIR,
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    
    # Optimizar lectura
    AUTOTUNE = tf.data.AUTOTUNE
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return val_ds

def main():
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"No se encontró el modelo en {BEST_MODEL_PATH}. Entrena el modelo primero.")
        return
        
    print("Cargando modelo...")
    model = tf.keras.models.load_model(BEST_MODEL_PATH, compile=False)
    
    # Compilar el modelo antes de evaluar
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    print("Cargando datos de validación...")
    try:
        val_ds = load_validation_data()
    except Exception as e:
        print(f"Error al cargar datos: {e}")
        return
        
    # Cargar nombres de clases
    if not os.path.exists(CLASSES_JSON_PATH):
        print(f"No se encontró {CLASSES_JSON_PATH}. No se puede mapear las clases.")
        return
        
    with open(CLASSES_JSON_PATH, 'r') as f:
        class_names = json.load(f)
        
    print("Evaluando modelo en el conjunto de validación...")
    loss, accuracy = model.evaluate(val_ds)
    print(f"Pérdida (Loss): {loss:.4f}")
    print(f"Precisión (Accuracy): {accuracy:.4f}")
    
    # Obtener predicciones detalladas
    print("Generando reporte de clasificación y matriz de confusión...")
    y_true = []
    y_pred = []
    
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        
    # Guardar reporte de clasificación
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    
    with open(REPORTS_DIR / "classification_report.txt", "w") as f:
        f.write(report)
        
    # Guardar matriz de confusión
    plot_confusion_matrix(y_true, y_pred, class_names)
    print(f"Reportes guardados en {REPORTS_DIR}")

if __name__ == "__main__":
    main()

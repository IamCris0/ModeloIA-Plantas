"""
Módulo de preprocesamiento de datos.
Se encarga de la carga de imágenes, división en entrenamiento y validación,
y aplicación de aumento de datos (Data Augmentation) si es necesario.
"""

import tensorflow as tf
from src.config import RAW_DATA_DIR, IMAGE_SIZE, BATCH_SIZE

def load_data(data_dir=RAW_DATA_DIR, validation_split=0.2, seed=42):
    """
    Carga y prepara los datasets de entrenamiento y validación desde el directorio.
    Asume que las imágenes están organizadas en subcarpetas por clase.
    
    Args:
        data_dir: Ruta al directorio base con las carpetas de clases.
        validation_split: Porcentaje de datos para validación.
        seed: Semilla para reproducibilidad.
        
    Returns:
        train_ds, val_ds: Datasets de TensorFlow para entrenamiento y validación.
        class_names: Lista con los nombres de las clases detectadas.
    """
    
    print(f"Cargando datos desde: {data_dir}")
    
    # Dataset de entrenamiento
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    
    # Dataset de validación
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    
    class_names = train_ds.class_names
    print(f"Clases detectadas: {class_names}")
    
    # Configurar el rendimiento pre-buscando (prefetch) datos en memoria
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds, class_names

def get_data_augmentation():
    """
    Retorna un modelo secuencial de Keras con capas de aumento de datos.
    Ideal para prevenir sobreajuste.
    """
    data_augmentation = tf.keras.Sequential([
      tf.keras.layers.RandomFlip("horizontal_and_vertical"),
      tf.keras.layers.RandomRotation(0.2),
      tf.keras.layers.RandomZoom(0.1),
    ])
    return data_augmentation

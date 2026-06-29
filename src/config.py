"""
Módulo de Configuración Global.
Centraliza las variables, hiperparámetros y rutas principales 
para el proyecto SmartAgro-Vision.
"""

import os
from pathlib import Path

# =====================================================================
# 1. RUTAS PRINCIPALES DEL PROYECTO
# =====================================================================
# Directorio raíz del proyecto (dos niveles arriba de este archivo)
BASE_DIR = Path(__file__).resolve().parent.parent

# Rutas a los directorios de datos
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TRAIN_DATA_DIR = RAW_DATA_DIR / "train"
VALID_DATA_DIR = RAW_DATA_DIR / "valid"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Rutas para guardar modelos y reportes
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Crear los directorios si no existen
os.makedirs(TRAIN_DATA_DIR, exist_ok=True)
os.makedirs(VALID_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# =====================================================================
# 2. CONFIGURACIÓN DEL MODELO Y ENTRENAMIENTO
# =====================================================================
# Nombre base del modelo
MODEL_NAME = "smartagro_mobilenetv2"

# Ruta completa donde se guardará el modelo entrenado
BEST_MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.keras"
# Archivo temporal para guardar las clases detectadas
CLASSES_JSON_PATH = MODELS_DIR / "classes.json"

# Hiperparámetros de las imágenes
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
IMAGE_CHANNELS = 3

# Hiperparámetros de entrenamiento
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4

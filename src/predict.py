"""
Módulo de Predicción Individual.
Permite cargar el modelo entrenado y realizar predicciones sobre una 
nueva imagen desde la línea de comandos, proporcionando recomendaciones.
"""

import sys
import os
import argparse
import json
from pathlib import Path
# pyrefly: ignore [missing-import]
import numpy as np

# Asegurar que el directorio raíz esté en el PYTHONPATH 
# para poder ejecutar como: python src/predict.py
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

# Importar TensorFlow suprimiendo advertencias innecesarias de info
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from src.config import BEST_MODEL_PATH, CLASSES_JSON_PATH, IMAGE_SIZE

def load_inference_model():
    """
    Carga el modelo pre-entrenado y el mapeo de nombres de clases.
    """
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(f"No se encontró el modelo en: {BEST_MODEL_PATH}. ¡Entrénalo primero!")
        
    model = tf.keras.models.load_model(BEST_MODEL_PATH, compile=False)
    
    # Cargar los nombres de las clases guardados durante el entrenamiento
    class_names = []
    if os.path.exists(CLASSES_JSON_PATH):
        with open(CLASSES_JSON_PATH, 'r') as f:
            class_names = json.load(f)
    else:
        # Fallback genérico si no se encuentra el archivo
        num_classes = model.output_shape[-1]
        class_names = [f"Clase_{i}" for i in range(num_classes)]
        
    return model, class_names

def get_recommendation(class_name):
    """
    Genera una recomendación básica agrícola dependiendo de la clase predicha.
    """
    class_lower = class_name.lower()
    
    if "sana" in class_lower or "healthy" in class_lower:
        return "La planta parece sana. Mantén el cronograma regular de riego y fertilización."
    elif "enferma" in class_lower or "disease" in class_lower or "blight" in class_lower:
        return "Signos de enfermedad detectados. Aisla la planta, revisa la humedad del suelo y aplica tratamiento fungicida/pesticida preventivo."
    else:
        return "Clase detectada. Monitorea el desarrollo de la planta y ante un empeoramiento, consulta con un ingeniero agrónomo."

def predict_single_image(image_path, model, class_names):
    """
    Carga, redimensiona, normaliza y predice la clase de una imagen.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"No se encontró la imagen en: {image_path}")

    # 1 y 2. Recibir ruta y Cargar la imagen
    # 3. Redimensionar la imagen a 224x224 (IMAGE_SIZE de config.py)
    img = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    
    # Convertir a arreglo numpy (Pixeles en rango [0, 255])
    img_array = tf.keras.utils.img_to_array(img)
    
    # Expandir dimensiones (Agregar dimensión del batch, de (224,224,3) a (1,224,224,3))
    img_array = tf.expand_dims(img_array, 0)
    
    # 4. Normalizar la imagen
    # NOTA TÉCNICA: MobileNetV2 normaliza los píxeles a rango [-1, 1].
    # En nuestro `src/train.py`, integramos la capa `mobilenet_v2.preprocess_input`
    # directamente dentro de la arquitectura del modelo. Por lo tanto, el modelo 
    # ya hace la normalización internamente y no debemos hacerla dos veces.
    
    # 5. Predecir la clase
    predictions = model.predict(img_array, verbose=0)
    
    # Extraer el índice con la probabilidad más alta
    predicted_class_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_class_index]
    
    # Calcular el porcentaje de confianza
    confidence = float(predictions[0][predicted_class_index])
    
    # Todas las probabilidades
    all_scores = {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))}
    
    return predicted_class, confidence, all_scores

def main():
    # 6. Preparar la ejecución por línea de comandos
    parser = argparse.ArgumentParser(description="Realiza una predicción individual sobre una imagen de hoja.")
    parser.add_argument("image_path", type=str, help="Ruta relativa o absoluta de la imagen (.jpg, .png).")
    args = parser.parse_args()
    
    try:
        # Cargar dependencias
        print("Cargando modelo de Deep Learning...")
        model, class_names = load_inference_model()
        
        # Realizar Inferencia
        predicted_class, confidence, _ = predict_single_image(args.image_path, model, class_names)
        
        # Generar recomendación
        recommendation = get_recommendation(predicted_class)
        
        # 6. Mostrar resultados
        print("\n" + "="*50)
        print("          RESULTADO DE LA PREDICCIÓN")
        print("="*50)
        print(f"📸 Imagen:           {args.image_path}")
        print(f"🌿 Clase Predicha:   {predicted_class.upper()}")
        print(f"📊 Confianza:        {confidence:.2%}")
        print("-" * 50)
        print(f"💡 Recomendación básica:\n   {recommendation}")
        print("="*50 + "\n")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    main()

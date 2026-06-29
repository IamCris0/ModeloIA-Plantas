# SmartAgro-Vision

## 1. Descripción del proyecto
SmartAgro-Vision es un proyecto personal con enfoque profesional diseñado para el análisis automatizado de imágenes en el sector agrícola. Utiliza técnicas avanzadas de Deep Learning para procesar imágenes de cultivos y proveer diagnósticos visuales. Este proyecto sirve además como una demostración técnica para portafolios académicos y profesionales.

## 2. Objetivo general
Desarrollar un sistema de visión artificial que permita clasificar imágenes de hojas de cultivos como sanas o enfermas usando Deep Learning, proporcionando una interfaz interactiva para realizar las predicciones.

## 3. Tecnologías usadas
- **Lenguaje**: Python
- **Deep Learning**: TensorFlow / Keras (MobileNetV2 para Transfer Learning)
- **Interfaz Gráfica**: Streamlit
- **Manipulación de Datos y Matemáticas**: NumPy, Pandas
- **Visión por Computadora y Procesamiento de Imágenes**: OpenCV (`opencv-python`), Pillow
- **Métricas y Evaluación**: Scikit-learn, Matplotlib, Seaborn

## 4. Estructura de carpetas
```text
smartagro-vision/
├── data/
│   ├── raw/                 # Imágenes originales sin procesar organizadas por carpetas (clases)
│   └── processed/           # Imágenes aumentadas/procesadas
├── notebooks/               # Jupyter notebooks para análisis exploratorio (EDA)
├── src/                     # Código fuente modularizado
│   ├── config.py            # Hiperparámetros y rutas globales
│   ├── preprocess.py        # Carga, partición y aumento de datos
│   ├── train.py             # Construcción y entrenamiento del modelo CNN
│   ├── evaluate.py          # Script de evaluación y generación de métricas
│   └── predict.py           # Funciones para la predicción de nuevas imágenes
├── app/                     # Interfaz de usuario
│   └── streamlit_app.py     # Aplicación web desarrollada con Streamlit
├── models/                  # Directorio donde se guarda el modelo entrenado (`smartagro_mobilenetv2.keras`)
├── reports/                 # Archivos de reporte (matriz de confusión, precision/recall)
├── requirements.txt         # Archivo de dependencias
├── README.md                # Este documento
└── main.py                  # Orquestador principal por línea de comandos
```

## 5. Instrucciones para crear entorno virtual
Se recomienda el uso de un entorno virtual para no tener conflictos con otras dependencias instaladas en tu sistema.

**En Windows (usando venv):**
```bash
python -m venv venv
venv\Scripts\activate
```

**En Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

## 6. Instrucciones para instalar dependencias
Una vez activado tu entorno virtual, instala todas las librerías necesarias ejecutando el siguiente comando en la raíz del proyecto:

```bash
pip install -r requirements.txt
```

## 7. Instrucciones para ejecutar la aplicación

**Paso A: Preparar datos y entrenar el modelo (Solo la primera vez)**
1. Coloca las imágenes de tus hojas dentro de `data/raw/` (ej. `data/raw/sanas/` y `data/raw/enfermas/`).
2. Entrena el modelo usando el CLI integrado:
```bash
python main.py --train
```

**Paso B: Evaluar el modelo (Opcional)**
Para generar un reporte de rendimiento y la matriz de confusión:
```bash
python main.py --evaluate
```

**Paso C: Iniciar la interfaz web**
Inicia la aplicación de Streamlit para subir imágenes y visualizarlas interactivamente en tu navegador:
```bash
streamlit run app/streamlit_app.py
```

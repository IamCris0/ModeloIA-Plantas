"""
Aplicación web principal de SmartAgro Vision.
Proporciona una interfaz limpia y profesional para realizar 
predicciones en imágenes de cultivos utilizando Streamlit.
"""

import sys
import os
import tempfile
from pathlib import Path

# Añadir el directorio raíz al path para importar módulos de src/
base_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(base_dir))

# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
from PIL import Image

from src.predict import load_inference_model, predict_single_image, get_recommendation

# =====================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS
# =====================================================================
st.set_page_config(
    page_title="SmartAgro Vision",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Diseño profesional con CSS personalizado
st.markdown("""
    <style>
    /* Estilo general del contenedor principal */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Estilos del título principal */
    .main-title {
        color: #2e7d32;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0px;
    }
    /* Estilos del subtítulo */
    .sub-title {
        color: #666;
        font-size: 1.1rem;
        text-align: center;
        margin-top: 5px;
        margin-bottom: 30px;
    }
    /* Estilo de los resultados con alto contraste */
    .result-box {
        background-color: #2e7d32;
        color: #ffffff;
        padding: 20px;
        border-radius: 8px;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .result-box h3, .result-box p, .result-box strong {
        color: #ffffff !important;
    }
    .recommendation-box {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        padding: 15px;
        border-radius: 5px;
        margin-top: 15px;
        color: #0d47a1;
    }
    </style>
""", unsafe_allow_html=True)


# =====================================================================
# FUNCIONES AUXILIARES
# =====================================================================
def format_class_name(name):
    """
    Convierte los nombres técnicos de las clases a texto legible.
    Ejemplo: Tomato___Late_blight -> Tomato - Late blight
    """
    return name.replace('___', ' - ').replace('_', ' ')

@st.cache_resource
def get_model():
    """
    Carga el modelo en caché para no recargarlo cada vez 
    que el usuario interactúa con la interfaz.
    """
    try:
        model, class_names = load_inference_model()
        return model, class_names, None
    except Exception as e:
        return None, None, str(e)


# =====================================================================
# CARGA DEL MODELO
# =====================================================================
model, class_names, error_msg = get_model()


# =====================================================================
# INTERFAZ DE USUARIO
# =====================================================================
# 1. Título principal
st.markdown("<h1 class='main-title'>🌿 SmartAgro Vision</h1>", unsafe_allow_html=True)

# 2. Descripción breve del sistema
st.markdown("<p class='sub-title'>Sistema de Inteligencia Artificial para el Diagnóstico Visual de Cultivos</p>", unsafe_allow_html=True)

st.write(
    "Bienvenido. Esta herramienta utiliza un modelo avanzado de **Deep Learning** "
    "para clasificar imágenes de hojas de cultivos, permitiéndote identificar rápidamente "
    "si la planta se encuentra sana o si presenta algún indicio de enfermedad."
)

st.markdown("---")

# Verificar si hay errores al cargar el modelo
if error_msg:
    st.error("Error crítico: No se pudo cargar el modelo de predicción.")
    st.warning(f"Detalle técnico: {error_msg}")
    st.info("💡 Asegúrate de haber entrenado el modelo previamente ejecutando: `python main.py --train`")
    st.stop()

# 3. Opción para subir una imagen
st.subheader("Sube la imagen de la hoja")
uploaded_file = st.file_uploader("Formatos permitidos: JPG, JPEG, PNG", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 4. Vista previa de la imagen cargada
    image = Image.open(uploaded_file)
    
    col_img, col_info = st.columns([1, 1])
    with col_img:
        # Reemplazo de use_column_width=True deprecado
        st.image(image, caption="Vista previa de la hoja", use_container_width=True)
    
    with col_info:
        st.write("**Detalles de la imagen:**")
        st.write(f"- Archivo: `{uploaded_file.name}`")
        st.write(f"- Formato: `{image.format}`")
        st.write(f"- Tamaño original: `{image.size[0]}x{image.size[1]} px`")
        
        st.write("") # Espaciador
        
        # 5. Botón para analizar imagen
        analyze_button = st.button("🔍 Analizar Imagen", use_container_width=True, type="primary")

    if analyze_button:
        with st.spinner("Ejecutando modelo de Deep Learning..."):
            # Guardar el archivo temporalmente en disco
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                # Realizar la predicción (requiere que src/predict.py retorne las 3 variables)
                predicted_class, confidence, all_scores = predict_single_image(tmp_path, model, class_names)
                recommendation = get_recommendation(predicted_class)
                
                # Convertir nombre a un formato legible
                readable_class = format_class_name(predicted_class)
                
                # 6. Resultado de clasificación y 7. Porcentaje de confianza (con alto contraste)
                st.markdown(f"""
                <div class="result-box">
                    <h3 style='margin-top:0;'>Clasificación Resultante</h3>
                    <p style='font-size: 1.2rem; margin-bottom: 5px;'><strong>Clase detectada:</strong> {readable_class}</p>
                    <p style='font-size: 1.2rem; margin-bottom: 5px;'><strong>Nivel de confianza:</strong> {confidence:.2%}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("")
                
                # Alertas según nivel de confianza
                if confidence < 0.60:
                    st.warning("⚠️ Predicción de baja confianza. Se recomienda subir una imagen más clara y centrada de una sola hoja.")
                elif confidence < 0.80:
                    st.info("ℹ️ Predicción moderada. Revisar visualmente antes de tomar una decisión.")
                else:
                    st.success("✅ Predicción con alta confianza.")
                
                # 8. Recomendación básica
                st.markdown(f"""
                <div class="recommendation-box">
                    <h4 style='margin-top:0; color: #1976d2;'>💡 Recomendación</h4>
                    <p>{recommendation}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Mostrar el Top 3 de clases más probables
                st.write("---")
                st.write("### 🔝 Top 3 Probabilidades")
                
                # Ordenar las probabilidades de mayor a menor
                sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:3]
                
                for cls_name, score in sorted_scores:
                    readable_top_class = format_class_name(cls_name)
                    st.write(f"**{readable_top_class}**: {score:.2%}")
                    st.progress(float(score))
                
            except Exception as e:
                st.error(f"Ocurrió un error al analizar la imagen: {str(e)}")
            finally:
                # Limpiar el archivo temporal
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)


# 9. Sección de limitaciones del modelo
st.markdown("---")
with st.expander("⚠️ Ver Limitaciones del Modelo"):
    st.write("""
    - **Falsos positivos/negativos**: Este sistema es una herramienta de apoyo y sus resultados no reemplazan el diagnóstico de un ingeniero agrónomo profesional.
    - **Condiciones de iluminación**: El modelo es susceptible a variaciones extremas de luz. Procura subir imágenes claras, bien iluminadas y enfocadas en la hoja.
    - **Fondo de la imagen**: Imágenes con fondos muy ruidosos o múltiples hojas superpuestas pueden reducir la precisión de la predicción.
    - **Clases limitadas**: El modelo solo puede predecir aquellas clases (enfermedades/plantas) con las que fue entrenado en la carpeta `data/raw`. Si se sube una planta completamente distinta, el resultado no será válido.
    """)

st.markdown("<p style='text-align: center; color: #aaa; font-size: 0.8rem; margin-top: 30px;'>Desarrollado para Portafolio Profesional</p>", unsafe_allow_html=True)

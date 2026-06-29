"""
Punto de entrada principal para el proyecto SmartAgro-Vision.
Proporciona una interfaz de línea de comandos (CLI) para ejecutar
las diferentes fases del proyecto.
"""

import argparse
import sys
import os

from src.train import main as train_main
from src.evaluate import main as evaluate_main

def main():
    parser = argparse.ArgumentParser(description="SmartAgro-Vision CLI")
    
    parser.add_argument(
        '--train',
        action='store_true',
        help='Ejecutar el proceso de entrenamiento del modelo.'
    )
    
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Ejecutar la evaluación del modelo guardado y generar reportes.'
    )
    
    parser.add_argument(
        '--app',
        action='store_true',
        help='Instrucciones para iniciar la aplicación Streamlit.'
    )

    args = parser.parse_args()

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    if args.train:
        print("--- Iniciando Entrenamiento ---")
        train_main()
        
    if args.evaluate:
        print("--- Iniciando Evaluación ---")
        evaluate_main()
        
    if args.app:
        print("--- Iniciar Aplicación ---")
        print("Para iniciar la interfaz web interactiva, ejecuta el siguiente comando en tu terminal:")
        print("\n    streamlit run app/streamlit_app.py\n")

if __name__ == "__main__":
    main()

"""Exporta tu modelo al formato de la librería transformers (Hugging Face).

Uso:
    uv run scripts/convertir_modelo.py
    uv run scripts/convertir_modelo.py --lora salidas/pesos/lora.pth   # lo funde dentro

¿Nuevo en el tema? Lee primero guia/09-conversion.md
"""
import argparse
from pathlib import Path

from pandora.conversion import exportar
from pandora.entrenamiento import anadir_desde, cargar_partida
from pandora.lora import cargar_lora, fusionar_lora
from pandora.rutas import DIR_EXPORTADOS, RUTA_TOKENIZADOR


def main():
    """Carga los pesos y los escribe en el formato nuevo.

    Ejemplo:
        uv run scripts/convertir_modelo.py --desde salidas/pesos/preentrenado.pth
    """
    parser = argparse.ArgumentParser(description="Exportar a formato transformers (Qwen3)")
    anadir_desde(parser, "chat")
    parser.add_argument("--lora", type=Path, default=None, help="adaptador que se funde en el modelo")
    parser.add_argument("--tokenizador", type=Path, default=RUTA_TOKENIZADOR)
    parser.add_argument("--destino", type=Path, default=DIR_EXPORTADOS / "pandora")
    args = parser.parse_args()

    modelo = cargar_partida(parser, args.desde)
    if args.lora:
        fusionar_lora(cargar_lora(modelo, args.lora))
    exportar(modelo, args.tokenizador, args.destino)
    print(f"Modelo exportado en {args.destino}")


if __name__ == "__main__":
    main()

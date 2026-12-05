"""Ofrece tu modelo a otros programas mediante una API por HTTP.

Uso:
    uv run scripts/servir_api.py
    # después: http://127.0.0.1:8000

¿Nuevo en el tema? Lee primero guia/10-servidor-api.md
"""
import argparse

from pandora.conversacion import anadir_opciones_modelo, cargar_para_usar
from pandora.servidor import anadir_opciones_red, crear_manejador, servir


def main():
    """Carga el modelo y arranca el servidor.

    Ejemplo:
        uv run scripts/servir_api.py --puerto 8001
    """
    parser = argparse.ArgumentParser(description="Servidor API", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    anadir_opciones_modelo(parser)
    anadir_opciones_red(parser, 8000)
    args = parser.parse_args()

    modelo, tokenizador = cargar_para_usar(parser, args)
    servir(crear_manejador(modelo, tokenizador), args.direccion, args.puerto)


if __name__ == "__main__":
    main()

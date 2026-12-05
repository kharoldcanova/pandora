"""Abre una página web para conversar con tu modelo.

Uso:
    uv run scripts/web_demo.py
    # después: http://127.0.0.1:8080

¿Nuevo en el tema? Lee primero guia/11-web.md
"""
import argparse

from pandora.conversacion import anadir_opciones_modelo, cargar_para_usar
from pandora.servidor import anadir_opciones_red, servir
from pandora.web import crear_manejador_web


def main():
    """Carga el modelo y arranca el servidor.

    Ejemplo:
        uv run scripts/web_demo.py --puerto 8081
    """
    parser = argparse.ArgumentParser(description="Web demo", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    anadir_opciones_modelo(parser)
    anadir_opciones_red(parser, 8080)
    args = parser.parse_args()

    modelo, tokenizador = cargar_para_usar(parser, args)
    servir(crear_manejador_web(modelo, tokenizador), args.direccion, args.puerto)


if __name__ == "__main__":
    main()

"""Mide cuántas cuentas acierta un modelo en preguntas que no usó para entrenar.

Uso:
    uv run scripts/evaluar_razonamiento.py --pesos salidas/pesos/razonamiento.pth

¿Nuevo en el tema? Lee primero guia/12-razonamiento.md
"""
import argparse

from pandora.conversacion import anadir_opciones_modelo, cargar_para_usar
from pandora.razonamiento import medir_aciertos
from pandora.rutas import RUTA_EXAMEN


def main():
    """Carga el modelo y le pone el examen.

    Ejemplo:
        uv run scripts/evaluar_razonamiento.py --cantidad 200
    """
    parser = argparse.ArgumentParser(description="Examen de cuentas", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    anadir_opciones_modelo(parser)
    parser.add_argument("--examen", default=RUTA_EXAMEN)
    parser.add_argument("--cantidad", type=int, default=100)
    args = parser.parse_args()

    modelo, tokenizador = cargar_para_usar(parser, args)
    aciertos = medir_aciertos(modelo, tokenizador, args.examen, args.cantidad)
    print(f"Aciertos: {aciertos:.1%} de {args.cantidad} preguntas")


if __name__ == "__main__":
    main()

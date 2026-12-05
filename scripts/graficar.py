"""Dibuja una gráfica que compara varios entrenamientos.

Uso:
    uv run scripts/graficar.py                              # todos los registros
    uv run scripts/graficar.py preentrenado prueba --metrica perdida

¿Nuevo en el tema? Lee primero guia/07-registro.md
"""
import argparse
from pathlib import Path

from pandora.registro import dibujar_grafica
from pandora.rutas import DIR_REGISTROS, DIR_SALIDAS


def main():
    """Lee los registros pedidos y guarda la imagen.

    Ejemplo:
        uv run scripts/graficar.py chat razonamiento
    """
    parser = argparse.ArgumentParser(description="Gráfica de entrenamientos")
    parser.add_argument("nombres", nargs="*", help="nombres de los entrenamientos (vacío = todos)")
    parser.add_argument("--metrica", default="perdida", help="perdida, recompensa, lr...")
    parser.add_argument("--dir_registros", type=Path, default=DIR_REGISTROS)
    parser.add_argument("--destino", type=Path, default=DIR_SALIDAS / "grafica.svg")
    args = parser.parse_args()

    rutas = [args.dir_registros / f"{nombre}.jsonl" for nombre in args.nombres]
    rutas = rutas or sorted(args.dir_registros.glob("*.jsonl"))
    if not rutas or not all(ruta.exists() for ruta in rutas):
        parser.error(f"No encuentro esos registros en {args.dir_registros}. Entrena algo primero.")
    try:
        imagen = dibujar_grafica(rutas, args.metrica)
    except ValueError as error:
        parser.error(str(error))
    args.destino.parent.mkdir(parents=True, exist_ok=True)
    args.destino.write_text(imagen, encoding="utf-8")
    print(f"Gráfica guardada en {args.destino}. Ábrela en VS Code o en el navegador.")


if __name__ == "__main__":
    main()

"""Crea los datos de los temas avanzados (cuentas en español, sin descargas).

Genera razonamiento, preferencias, refuerzo y herramientas, más un "examen"
(preguntas nuevas que no se usan para entrenar).

Uso:
    uv run scripts/preparar_datos_avanzados.py

¿Nuevo en el tema? Lee primero guia/12-razonamiento.md
"""
import argparse
import random
from pathlib import Path

from pandora.jsonl import escribir_linea
from pandora.problemas import (
    crear_cuenta,
    ejemplo_directo,
    ejemplo_herramienta,
    ejemplo_preferencia,
    ejemplo_razonamiento,
    ejemplo_refuerzo,
)
from pandora.rutas import DIR_DATOS


def escribir(ruta: Path, cantidad: int, crear):
    """Escribe "cantidad" ejemplos creados por la función crear().

    Ejemplo:
        escribir(Path("datos/refuerzo.jsonl"), 10, lambda: ejemplo_refuerzo(crear_cuenta(azar)))
    """
    with ruta.open("w", encoding="utf-8") as archivo:
        for _ in range(cantidad):
            escribir_linea(archivo, crear())
    print(f"{cantidad:,} ejemplos en {ruta}")


def main():
    """Genera todos los archivos.

    Ejemplo:
        uv run scripts/preparar_datos_avanzados.py --cantidad 5000
    """
    parser = argparse.ArgumentParser(description="Crea datos de cuentas para los temas avanzados")
    parser.add_argument("--salida", type=Path, default=DIR_DATOS)
    parser.add_argument("--cantidad", type=int, default=20_000, help="ejemplos de cada tipo")
    parser.add_argument("--semilla", type=int, default=7)
    args = parser.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    # Primero se apartan las preguntas del examen: no pueden aparecer al entrenar,
    # o no sabríamos si el modelo aprendió a contar o solo memorizó.
    azar_examen = random.Random(args.semilla + 1)
    examen = [crear_cuenta(azar_examen) for _ in range(500)]
    apartadas = {cuenta["pregunta"] for cuenta in examen}
    azar = random.Random(args.semilla)

    def cuenta_nueva() -> dict:
        """Inventa una cuenta que no esté en el examen.

        Ejemplo:
            cuenta_nueva()["pregunta"]
        """
        cuenta = crear_cuenta(azar)
        while cuenta["pregunta"] in apartadas:
            cuenta = crear_cuenta(azar)
        return cuenta

    tipos = {"razonamiento": ejemplo_razonamiento, "directo": ejemplo_directo, "refuerzo": ejemplo_refuerzo,
             "herramientas": ejemplo_herramienta,
             "preferencias": lambda cuenta: ejemplo_preferencia(cuenta, azar)}
    for nombre, crear in tipos.items():
        escribir(args.salida / f"{nombre}.jsonl", args.cantidad, lambda: crear(cuenta_nueva()))
    pendientes = iter(examen)
    escribir(args.salida / "refuerzo_examen.jsonl", len(examen), lambda: ejemplo_refuerzo(next(pendientes)))


if __name__ == "__main__":
    main()

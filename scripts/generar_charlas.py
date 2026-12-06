"""Pide a un modelo de Ollama que escriba charlas casuales para entrenar a Pandora.

Se puede cortar con Ctrl+C y volver a lanzar: continúa donde se quedó.

Uso:
    uv run scripts/generar_charlas.py --cantidad 20                 # prueba rápida
    uv run scripts/generar_charlas.py --modelo qwen3:4b --cantidad 5000

Después, vuelve a preparar los datos de chat para incluirlas:
    uv run scripts/preparar_datos.py --solo chat

¿Nuevo en el tema? Lee primero guia/23-destilacion-datos.md
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pandora.destilacion_datos import URL_OLLAMA, generar_charla
from pandora.jsonl import escribir_linea, leer_jsonl
from pandora.rutas import RUTA_CHARLAS_GENERADAS


def ultima_semilla(ruta: Path) -> int:
    """Semilla de la última charla guardada, para continuar sin repetir encargos (-1 si no hay ninguna).

    Ejemplo:
        ultima_semilla(Path("datos/charlas_generadas.jsonl"))  # 41
    """
    return max((fila["semilla"] for fila in leer_jsonl(ruta)), default=-1) if ruta.exists() else -1


def main():
    """Genera charlas en paralelo y las va guardando una a una.

    Ejemplo:
        uv run scripts/generar_charlas.py --cantidad 100 --hilos 2
    """
    parser = argparse.ArgumentParser(description="Genera charlas con un modelo de Ollama",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--modelo", default="qwen3:4b", help="modelo de Ollama que escribe las charlas")
    parser.add_argument("--cantidad", type=int, default=3000, help="charlas a añadir en esta ejecución")
    parser.add_argument("--hilos", type=int, default=2, help="peticiones a la vez (Ollama las reparte en la GPU)")
    parser.add_argument("--salida", type=Path, default=RUTA_CHARLAS_GENERADAS)
    parser.add_argument("--url", default=URL_OLLAMA, help="dirección de Ollama")
    args = parser.parse_args()

    inicio = ultima_semilla(args.salida) + 1
    print(f"Escribiendo con {args.modelo} en {args.salida} (desde la semilla {inicio}). Ctrl+C para parar.")
    candado, reloj = threading.Lock(), time.time()
    contador = {"buenas": 0, "malas": 0}

    def trabajar(semilla: int):
        """Genera una charla y la guarda si es válida.

        Ejemplo:
            trabajar(12)
        """
        try:
            charla = generar_charla(args.modelo, semilla, args.url)
        except OSError as error:  # Ollama no responde o tarda demasiado
            print(f"  semilla {semilla}: error de conexión ({error})")
            charla = None
        with candado:
            if charla is None:
                contador["malas"] += 1
                return
            with args.salida.open("a", encoding="utf-8") as archivo:
                escribir_linea(archivo, {"conversations": charla, "semilla": semilla, "modelo": args.modelo})
            contador["buenas"] += 1
            if contador["buenas"] % 10 == 0:
                minutos = (time.time() - reloj) / 60
                ritmo = contador["buenas"] / max(minutos, 1e-9)
                print(f"  {contador['buenas']:,} charlas ({contador['malas']} descartadas) | "
                      f"{ritmo:.1f} por minuto | faltan unos {(args.cantidad - contador['buenas']) / ritmo:.0f} min",
                      flush=True)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    # Se lanzan algo más de encargos de los pedidos, porque algunos se descartan.
    with ThreadPoolExecutor(args.hilos) as grupo:
        try:
            semilla = inicio
            while contador["buenas"] < args.cantidad:
                pendientes = [grupo.submit(trabajar, semilla + i) for i in range(args.hilos * 4)]
                for tarea in pendientes:
                    tarea.result()
                semilla += args.hilos * 4
        except KeyboardInterrupt:
            print("\nParado. Vuelve a lanzar el mismo comando para continuar.")
    print(f"Listo: {contador['buenas']:,} charlas nuevas, {contador['malas']} descartadas.")
    if contador["buenas"]:
        with args.salida.open(encoding="utf-8") as archivo:
            ejemplo = json.loads(archivo.readline())["conversations"]
        print("Ejemplo:", *(f"  {m['role']}: {m['content']}" for m in ejemplo), sep="\n")


if __name__ == "__main__":
    main()

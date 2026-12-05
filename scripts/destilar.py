"""Destilación: un alumno aprende de tus datos y de un modelo maestro mayor.

Uso (primero crea el maestro, ver la guía):
    uv run scripts/destilar.py --maestro salidas/pesos/maestro.pth

¿Nuevo en el tema? Lee primero guia/13-destilacion.md
"""
from pathlib import Path

from pandora.datos import DatasetChat
from pandora.destilacion import crear_perdida_destilacion
from pandora.entrenamiento import (
    anadir_desde,
    cargar_partida,
    comprobar_checkpoint,
    crear_argumentos,
    entrenar,
    fijar_semilla,
    ruta_checkpoint,
)
from pandora.modelo import Pandora
from pandora.rutas import DIR_PESOS
from pandora.tokenizador import Tokenizador


def main():
    """Carga maestro y alumno y entrena al alumno.

    Ejemplo:
        uv run scripts/destilar.py --alfa 0.3 --temperatura 2
    """
    parser = crear_argumentos("Destilación", datos="datos/chat.jsonl", nombre="destilado",
                              epocas=2, batch_size=16, acumulacion=4, lr=5e-5, max_len=512)
    anadir_desde(parser, "preentrenado")
    parser.add_argument("--maestro", type=Path, default=DIR_PESOS / "maestro.pth", help="modelo que enseña")
    parser.add_argument("--alfa", type=float, default=0.5, help="peso de los datos frente al maestro")
    parser.add_argument("--temperatura", type=float, default=1.5, help="suaviza las opiniones")
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    alumno = Pandora.cargar(ruta_checkpoint(args)) if args.reanudar else cargar_partida(parser, args.desde)
    maestro = cargar_partida(parser, args.maestro)
    if maestro.config.vocab_size != alumno.config.vocab_size:
        parser.error("Maestro y alumno deben usar el mismo tokenizer.")
    entrenar(alumno, DatasetChat(args.datos, tokenizador, args.max_len), args,
             calcular_perdida=crear_perdida_destilacion(maestro, args.alfa, args.temperatura))


if __name__ == "__main__":
    main()

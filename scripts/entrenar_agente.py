"""Refuerzo para agentes: se premia la conversación completa con herramientas.

Uso (parte del modelo entrenado con herramientas, ver la guía):
    uv run scripts/entrenar_agente.py --max_pasos 100

¿Nuevo en el tema? Lee primero guia/17-agentes.md
"""
from pandora.entrenamiento import (
    anadir_desde,
    cargar_partida,
    comprobar_checkpoint,
    crear_argumentos,
    entrenar,
    fijar_semilla,
    ruta_checkpoint,
)
from pandora.grpo import crear_perdida_grpo
from pandora.herramientas import muestrear_agente
from pandora.modelo import Pandora
from pandora.refuerzo import DatasetRefuerzo, anadir_opciones_refuerzo
from pandora.tokenizador import Tokenizador


def main():
    """Carga el modelo y su referencia, y entrena con recompensas.

    Ejemplo:
        uv run scripts/entrenar_agente.py --muestras 8
    """
    parser = crear_argumentos("Refuerzo de agentes", datos="datos/refuerzo.jsonl", nombre="agente_rl",
                              epocas=1, batch_size=2, acumulacion=1, lr=5e-6, max_len=256)
    anadir_desde(parser, "agente")
    anadir_opciones_refuerzo(parser)
    parser.set_defaults(num_workers=0, mostrar_cada=10, guardar_cada=100)
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    referencia = cargar_partida(parser, args.desde)
    modelo = Pandora.cargar(ruta_checkpoint(args) if args.reanudar else args.desde)
    perdida = crear_perdida_grpo(referencia, tokenizador, args, muestrear=muestrear_agente)
    entrenar(modelo, DatasetRefuerzo(args.datos), args, calcular_perdida=perdida, agrupar=list)


if __name__ == "__main__":
    main()

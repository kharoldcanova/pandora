"""PPO: aprendizaje por refuerzo con actor y crítico.

Uso:
    uv run scripts/entrenar_ppo.py --max_pasos 200

¿Nuevo en el tema? Lee primero guia/15-ppo.md
"""
from pandora.entrenamiento import (
    anadir_desde,
    cargar_partida,
    comprobar_checkpoint,
    crear_argumentos,
    entrenar,
    fijar_semilla,
)
from pandora.ppo import ActorCritico, crear_perdida_ppo
from pandora.refuerzo import DatasetRefuerzo, anadir_opciones_refuerzo
from pandora.tokenizador import Tokenizador


def main():
    """Prepara actor, crítico y referencia, y entrena con recompensas.

    Ejemplo:
        uv run scripts/entrenar_ppo.py --muestras 8 --reutilizar 4
    """
    parser = crear_argumentos("PPO", datos="datos/refuerzo.jsonl", nombre="ppo",
                              epocas=1, batch_size=2, acumulacion=1, lr=5e-6, max_len=256)
    anadir_desde(parser, "chat")
    anadir_opciones_refuerzo(parser)
    parser.add_argument("--recorte", type=float, default=0.2, help="cambio máximo premiado")
    parser.add_argument("--reutilizar", type=int, default=3, help="actualizaciones por cada tanda de respuestas")
    parser.set_defaults(num_workers=0, mostrar_cada=10, guardar_cada=100)
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    referencia = cargar_partida(parser, args.desde)
    pareja = ActorCritico(cargar_partida(parser, args.desde))
    entrenar(pareja, DatasetRefuerzo(args.datos), args,
             calcular_perdida=crear_perdida_ppo(referencia, tokenizador, args),
             guardar_pesos=pareja.actor.guardar, agrupar=list)


if __name__ == "__main__":
    main()

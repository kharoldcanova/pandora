"""DPO: ajusta el modelo con pares de respuesta preferida y rechazada.

Uso:
    uv run scripts/entrenar_dpo.py

¿Nuevo en el tema? Lee primero guia/14-dpo.md
"""
from pandora.dpo import DatasetPreferencias, crear_perdida_dpo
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
from pandora.tokenizador import Tokenizador


def main():
    """Carga el modelo y su referencia, y aplica DPO.

    Ejemplo:
        uv run scripts/entrenar_dpo.py --beta 0.2
    """
    parser = crear_argumentos("DPO", datos="datos/preferencias.jsonl", nombre="dpo",
                              epocas=1, batch_size=16, acumulacion=1, lr=2e-5, max_len=128)
    anadir_desde(parser, "chat")
    parser.add_argument("--beta", type=float, default=0.15, help="intensidad de la preferencia")
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    referencia = cargar_partida(parser, args.desde)
    modelo = Pandora.cargar(ruta_checkpoint(args) if args.reanudar else args.desde)
    entrenar(modelo, DatasetPreferencias(args.datos, tokenizador, args.max_len), args,
             calcular_perdida=crear_perdida_dpo(referencia, args.beta))


if __name__ == "__main__":
    main()

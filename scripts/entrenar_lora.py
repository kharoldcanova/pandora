"""Especializa tu modelo en un tema propio entrenando solo un adaptador LoRA.

Uso:
    uv run scripts/entrenar_lora.py                      # aprende datos/tema_propio.jsonl
    uv run scripts/chatear.py --lora salidas/pesos/lora.pth

¿Nuevo en el tema? Lee primero guia/08-lora.md
"""
from pandora.datos import DatasetChat
from pandora.entrenamiento import (
    anadir_desde,
    cargar_partida,
    comprobar_checkpoint,
    crear_argumentos,
    entrenar,
    fijar_semilla,
)
from pandora.lora import aplicar_lora, guardar_lora
from pandora.tokenizador import Tokenizador


def main():
    """Añade LoRA al modelo de chat y lo entrena con tus ejemplos.

    Ejemplo:
        uv run scripts/entrenar_lora.py --rango 16 --epocas 40
    """
    parser = crear_argumentos("LoRA", datos="datos/tema_propio.jsonl", nombre="lora",
                              epocas=150, batch_size=8, acumulacion=1, lr=3e-3, max_len=128)
    anadir_desde(parser, "chat")
    parser.set_defaults(mostrar_cada=50)
    parser.add_argument("--rango", type=int, default=8, help="tamaño del adaptador")
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    modelo = aplicar_lora(cargar_partida(parser, args.desde), args.rango)
    entrenar(modelo, DatasetChat(args.datos, tokenizador, args.max_len), args,
             guardar_pesos=lambda ruta: guardar_lora(modelo, ruta))


if __name__ == "__main__":
    main()

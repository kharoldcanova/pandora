"""Paso 3: preentrenamiento. El modelo aprende español prediciendo la siguiente palabra.

Al terminar sabrá continuar textos, pero todavía no responder preguntas.

Adaptado de trainer/train_pretrain.py de MiniMind (Apache 2.0).

Uso:
    uv run scripts/preentrenar.py
    uv run scripts/preentrenar.py --reanudar        # continuar tras una interrupción
    uv run torchrun --nproc_per_node 2 scripts/preentrenar.py   # 2 tarjetas (guia/20)

¿Nuevo en el tema? Lee primero guia/04-entrenamiento.md
"""
from pandora.datos import DatasetPreentrenamiento
from pandora.entrenamiento import (
    comprobar_checkpoint,
    crear_argumentos,
    entrenar,
    fijar_semilla,
    ruta_checkpoint,
)
from pandora.modelo import Configuracion, Pandora
from pandora.tokenizador import Tokenizador


def main():
    """Crea un modelo nuevo y lo entrena con texto corrido.

    Ejemplo:
        uv run scripts/preentrenar.py --epocas 2 --batch_size 32
    """
    parser = crear_argumentos("Preentrenamiento", datos="datos/preentrenamiento.jsonl", nombre="preentrenado",
                              epocas=1, batch_size=32, acumulacion=2, lr=5e-4, max_len=512)
    parser.add_argument("--hidden_size", type=int, default=256, help="tamaño del vector de cada token")
    parser.add_argument("--num_capas", type=int, default=8, help="bloques Transformer")
    parser.add_argument("--moe", action="store_true", help="usar mezcla de expertos (guia/19-moe.md)")
    parser.add_argument("--num_expertos", type=int, default=4, help="expertos por capa, con --moe")
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    if args.reanudar:
        modelo = Pandora.cargar(ruta_checkpoint(args))
    else:
        modelo = Pandora(Configuracion(vocab_size=tokenizador.vocab_size, hidden_size=args.hidden_size,
                                       num_capas=args.num_capas, usar_moe=args.moe,
                                       num_expertos=args.num_expertos))
    entrenar(modelo, DatasetPreentrenamiento(args.datos, tokenizador, args.max_len), args)


if __name__ == "__main__":
    main()

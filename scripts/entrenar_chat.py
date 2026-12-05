"""Paso 4: ajuste conversacional (SFT, Supervised Fine-Tuning).

Se parte del modelo preentrenado y se le enseña a responder: ahora solo se le
corrige en las respuestas del asistente. El learning rate es mucho menor para no
borrar lo que ya aprendió.

Adaptado de trainer/train_full_sft.py de MiniMind (Apache 2.0).

Uso:
    uv run scripts/entrenar_chat.py
    uv run scripts/entrenar_chat.py --reanudar

¿Nuevo en el tema? Lee primero guia/05-chat.md
"""
from pandora.datos import DatasetChat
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
    """Carga el modelo preentrenado y lo ajusta con conversaciones.

    Ejemplo:
        uv run scripts/entrenar_chat.py --epocas 4
    """
    parser = crear_argumentos("Ajuste conversacional (SFT)", datos="datos/chat.jsonl", nombre="chat",
                              epocas=4, batch_size=16, acumulacion=4, lr=5e-5, max_len=768)
    anadir_desde(parser, "preentrenado")
    args = parser.parse_args()

    comprobar_checkpoint(parser, args)
    fijar_semilla(args.semilla)
    tokenizador = Tokenizador(args.tokenizador)
    modelo = Pandora.cargar(ruta_checkpoint(args)) if args.reanudar else cargar_partida(parser, args.desde)
    entrenar(modelo, DatasetChat(args.datos, tokenizador, args.max_len), args)


if __name__ == "__main__":
    main()

"""El tokenizador: traduce texto a números y números a texto.

El ordenador no entiende palabras, solo números. Por eso cortamos el texto en
trozos (llamados "tokens") y a cada trozo le damos un número (su "id"):

    "Hola, ¿cómo estás?"
    -> "Hola"  ","  " ¿"  "c"  "ómo"  " estás"  "?"
    ->  4261    20   845    75   1504    4584     39

Explicación completa, sin conocimientos previos: guia/02-tokenizador.md
"""
from pathlib import Path

from tokenizers import Tokenizer

from pandora.rutas import RUTA_TOKENIZADOR

# Marcas especiales: no son texto, son señales para el modelo.
RELLENO = "<|relleno|>"      # hueco vacío: alarga los textos cortos para que todos midan igual
INICIO = "<|im_start|>"      # "aquí empieza un mensaje"
FIN = "<|im_end|>"           # "aquí termina": así el modelo sabe cuándo callarse
# Marcas para razonar (guia/12-razonamiento.md) y para usar herramientas (guia/17-agentes.md).
PENSAR_INICIO, PENSAR_FIN = "<think>", "</think>"
LLAMADA_INICIO, LLAMADA_FIN = "<tool_call>", "</tool_call>"
RESULTADO_INICIO, RESULTADO_FIN = "<tool_response>", "</tool_response>"
TOKENS_ESPECIALES = [RELLENO, INICIO, FIN, PENSAR_INICIO, PENSAR_FIN,
                     LLAMADA_INICIO, LLAMADA_FIN, RESULTADO_INICIO, RESULTADO_FIN]


class Tokenizador:
    """Nuestro traductor entre texto y números.

    Usa el vocabulario (la lista de trozos conocidos) que se creó con
    scripts/entrenar_tokenizador.py.

    Ejemplo:
        tokenizador = Tokenizador()
        ids = tokenizador.codificar("¿Cómo estás?")
        tokenizador.decodificar(ids)  # "¿Cómo estás?"
    """

    def __init__(self, ruta=RUTA_TOKENIZADOR):
        """Abre el archivo donde está guardado el vocabulario.

        Se ejecuta solo al escribir Tokenizador().

        Ejemplo:
            tokenizador = Tokenizador("salidas/tokenizador/tokenizer.json")
        """
        if not Path(ruta).exists():
            raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: uv run scripts/entrenar_tokenizador.py")
        self._bpe = Tokenizer.from_file(str(ruta))
        self.id_relleno = self._bpe.token_to_id(RELLENO)
        self.id_inicio = self._bpe.token_to_id(INICIO)
        self.id_fin = self._bpe.token_to_id(FIN)

    @property
    def vocab_size(self) -> int:
        """Cuántos trozos distintos conoce (el tamaño del vocabulario).

        Ejemplo:
            Tokenizador().vocab_size  # 6400
        """
        return self._bpe.get_vocab_size()

    def codificar(self, texto: str) -> list:
        """De texto a números: devuelve el número de cada trozo, en orden.

        Ejemplo:
            numeros = tokenizador.codificar("hola mundo")  # una lista de números
        """
        return self._bpe.encode(texto, add_special_tokens=False).ids

    def decodificar(self, ids: list, saltar_especiales: bool = True) -> str:
        """De números a texto: el camino contrario a codificar.

        saltar_especiales=True oculta las marcas como <|im_end|>.

        Ejemplo:
            tokenizador.decodificar([tokenizador.id_inicio], saltar_especiales=False)  # "<|im_start|>"
        """
        return self._bpe.decode(list(ids), skip_special_tokens=saltar_especiales)


def formatear_mensaje(mensaje: dict) -> str:
    """Escribe un mensaje con sus marcas.

    Si trae "reasoning_content" (razonamiento), va entre <think> y </think>.
    Si es de una herramienta ("tool"), se presenta entre <tool_response>.

    Ejemplo:
        formatear_mensaje({"role": "tool", "content": "42"})
    """
    quien, texto = mensaje["role"], mensaje["content"].strip()
    razonamiento = (mensaje.get("reasoning_content") or "").strip()
    if razonamiento:
        texto = f"{PENSAR_INICIO}\n{razonamiento}\n{PENSAR_FIN}\n{texto}"
    if quien == "tool":
        quien, texto = "user", f"{RESULTADO_INICIO}\n{texto}\n{RESULTADO_FIN}"
    return f"{INICIO}{quien}\n{texto}{FIN}\n"


def formatear_chat(mensajes: list, abrir_respuesta: bool = False) -> str:
    """Escribe una conversación tal como la lee el modelo, con sus marcas.

    El modelo siempre debe ver el mismo formato, al aprender y al conversar.
    Cada mensaje dice quién habla ("user" es la persona, "assistant" el modelo).

    abrir_respuesta=True añade al final "ahora le toca al asistente", para que
    el modelo escriba la respuesta.

    Ejemplo:
        formatear_chat([{"role": "user", "content": "Hola"}], abrir_respuesta=True)
        # "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n"
    """
    texto = "".join(formatear_mensaje(mensaje) for mensaje in mensajes)
    if abrir_respuesta:
        texto += f"{INICIO}assistant\n"
    return texto

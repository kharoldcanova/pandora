"""Datasets: convierten cada línea de un JSONL en tensores para entrenar.

Cada ejemplo devuelve (ids, etiquetas). Las etiquetas valen -100 en las
posiciones que no deben contar para la pérdida.

Adaptado de dataset/lm_dataset.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/01-datos.md
"""
import random

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from pandora.tokenizador import FIN, INICIO, formatear_chat

PROMPTS_SISTEMA = [
    "Eres Pandora, un modelo de lenguaje pequeño que responde en español.",
    "Eres un asistente útil. Responde en español con claridad.",
    "Eres Pandora. Intenta ayudar al usuario lo mejor que puedas.",
    "Eres una IA amable que da respuestas precisas en español.",
]


def anadir_sistema(conversacion: list, probabilidad: float = 0.2) -> list:
    """A veces antepone un mensaje de sistema, para que el modelo aprenda a usarlo.

    Ejemplo:
        anadir_sistema([{"role": "user", "content": "Hola"}], probabilidad=1.0)
    """
    if conversacion[0]["role"] != "system" and random.random() < probabilidad:
        return [{"role": "system", "content": random.choice(PROMPTS_SISTEMA)}] + conversacion
    return conversacion


# Quita tildes y signos de apertura, como al escribir deprisa en el móvil. La ñ se mantiene.
SIN_TILDES = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU", "¿¡")


def informalizar(texto: str) -> str:
    """Escribe el texto como lo haría alguien con prisa: sin tildes, sin ¿¡ y en minúsculas.

    Ejemplo:
        informalizar("¿Qué haces?")  # "que haces?"
    """
    return texto.translate(SIN_TILDES).lower()


def variar_escritura(conversacion: list, probabilidad: float = 0.3) -> list:
    """A veces escribe los mensajes del usuario de forma informal.

    Para el modelo, "¿Qué haces?" y "que haces?" son tokens distintos. Si solo ve
    la forma correcta, la informal le resulta una frase nueva y se pierde. Las
    respuestas del asistente no se tocan: queremos que él sí escriba bien.

    Ejemplo:
        variar_escritura([{"role": "user", "content": "¿Qué haces?"}], probabilidad=1.0)
        # [{"role": "user", "content": "que haces?"}]
    """
    return [{**mensaje, "content": informalizar(mensaje["content"])}
            if mensaje["role"] == "user" and random.random() < probabilidad else mensaje
            for mensaje in conversacion]


def es_conversacion_valida(conversacion: list) -> bool:
    """Comprueba que se alternen usuario y asistente, empezando y terminando bien, sin huecos.

    Ejemplo:
        es_conversacion_valida([{"role": "user", "content": "Hola"},
                                {"role": "assistant", "content": "¡Hola!"}])  # True
        es_conversacion_valida([{"role": "user", "content": "Hola"}])     # False: falta la respuesta
    """
    roles = [mensaje["role"] for mensaje in conversacion]
    return (len(roles) >= 2 and len(roles) % 2 == 0 and roles == ["user", "assistant"] * (len(roles) // 2)
            and all(mensaje["content"] for mensaje in conversacion))


def cargar_muestras(ruta):
    """Abre un JSONL con la librería datasets, que no lo carga entero en RAM.

    Ejemplo:
        muestras = cargar_muestras("datos/chat.jsonl")
    """
    return load_dataset("json", data_files=str(ruta), split="train")


def rellenar(ids: list, longitud: int, id_relleno: int) -> list:
    """Recorta o completa una lista de ids hasta la longitud exacta.

    Ejemplo:
        rellenar([5, 6], 4, 0)  # [5, 6, 0, 0]
    """
    ids = ids[:longitud]
    return ids + [id_relleno] * (longitud - len(ids))


def marcar_respuestas(ids: list, marca_inicio: list, marca_fin: list) -> list:
    """Crea etiquetas en las que solo se ven los tokens de las respuestas.

    Todo lo demás (sistema, preguntas, resultados de herramientas, relleno)
    queda en -100, que significa "aquí no se corrige".

    Ejemplo:
        etiquetas = marcar_respuestas(ids, marca_inicio, marca_fin)
    """
    etiquetas = [-100] * len(ids)
    largo_inicio, largo_fin = len(marca_inicio), len(marca_fin)
    posicion = 0
    while posicion < len(ids):
        if ids[posicion:posicion + largo_inicio] != marca_inicio:
            posicion += 1
            continue
        inicio = fin = posicion + largo_inicio
        while fin < len(ids) and ids[fin:fin + largo_fin] != marca_fin:
            fin += 1
        for indice in range(inicio, min(fin + largo_fin, len(ids))):
            etiquetas[indice] = ids[indice]
        posicion = fin + largo_fin
    return etiquetas


def codificar_conversacion(tokenizador, conversacion: list, max_len: int):
    """Convierte una conversación en los tensores (ids, etiquetas) para entrenar.

    Ejemplo:
        ids, etiquetas = codificar_conversacion(tokenizador, mensajes, max_len=256)
    """
    ids = tokenizador.codificar(formatear_chat(conversacion))
    ids = rellenar(ids, max_len, tokenizador.id_relleno)
    etiquetas = marcar_respuestas(ids, tokenizador.codificar(f"{INICIO}assistant\n"),
                                  tokenizador.codificar(f"{FIN}\n"))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(etiquetas, dtype=torch.long)


class DatasetPreentrenamiento(Dataset):
    """Texto corrido: el modelo aprende a predecir el siguiente token en todo él.

    Ejemplo:
        dataset = DatasetPreentrenamiento("datos/preentrenamiento.jsonl", tokenizador, max_len=512)
        ids, etiquetas = dataset[0]
    """

    def __init__(self, ruta, tokenizador, max_len: int = 512):
        """Abre el archivo de texto.

        Ejemplo:
            DatasetPreentrenamiento("datos/preentrenamiento.jsonl", tokenizador)
        """
        self.tokenizador = tokenizador
        self.max_len = max_len
        self.muestras = cargar_muestras(ruta)

    def __len__(self):
        """Número de ejemplos.

        Ejemplo:
            len(dataset)
        """
        return len(self.muestras)

    def __getitem__(self, indice):
        """Devuelve (ids, etiquetas) del ejemplo pedido.

        Ejemplo:
            ids, etiquetas = dataset[0]
        """
        tokenizador = self.tokenizador
        tokens = tokenizador.codificar(self.muestras[indice]["text"])[: self.max_len - 2]
        ids = rellenar([tokenizador.id_inicio] + tokens + [tokenizador.id_fin], self.max_len, tokenizador.id_relleno)
        ids = torch.tensor(ids, dtype=torch.long)
        etiquetas = ids.clone()
        etiquetas[ids == tokenizador.id_relleno] = -100
        return ids, etiquetas


class DatasetChat(Dataset):
    """Conversaciones: el modelo solo se corrige en las respuestas del asistente.

    Ejemplo:
        dataset = DatasetChat("datos/chat.jsonl", tokenizador, max_len=768)
        ids, etiquetas = dataset[0]
    """

    def __init__(self, ruta, tokenizador, max_len: int = 768, prob_sistema: float = 0.2,
                 prob_informal: float = 0.3):
        """Abre el archivo de conversaciones.

        prob_informal: probabilidad de que cada mensaje del usuario se escriba informal.

        Ejemplo:
            DatasetChat("datos/chat.jsonl", tokenizador, prob_sistema=0.0, prob_informal=0.0)
        """
        self.tokenizador = tokenizador
        self.max_len = max_len
        self.prob_sistema = prob_sistema
        self.prob_informal = prob_informal
        self.muestras = cargar_muestras(ruta)

    def __len__(self):
        """Número de conversaciones.

        Ejemplo:
            len(dataset)
        """
        return len(self.muestras)

    def __getitem__(self, indice):
        """Devuelve (ids, etiquetas) de la conversación pedida.

        Ejemplo:
            ids, etiquetas = dataset[0]
        """
        conversacion = variar_escritura(self.muestras[indice]["conversations"], self.prob_informal)
        conversacion = anadir_sistema(conversacion, self.prob_sistema)
        return codificar_conversacion(self.tokenizador, conversacion, self.max_len)

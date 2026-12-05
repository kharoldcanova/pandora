"""Piezas comunes del aprendizaje por refuerzo (PPO, GRPO y agentes).

Aquí no hay "respuesta modelo" que copiar. El modelo escribe, alguien puntúa
(la recompensa) y lo que puntúa alto se vuelve más probable.

Adaptado de trainer/train_ppo.py y train_grpo.py de MiniMind (Apache 2.0).
MiniMind puntúa con otro modelo de IA; aquí se usa una regla que se puede leer.

¿Nuevo en el tema? Lee primero guia/15-ppo.md
"""
import re

import torch
from torch.utils.data import Dataset

from pandora.conversacion import preparar_entrada, texto_generado
from pandora.datos import cargar_muestras
from pandora.modelo import log_probabilidades, media_por_ejemplo
from pandora.razonamiento import separar_razonamiento, ultimo_numero


class DatasetRefuerzo(Dataset):
    """Preguntas con su solución: {"conversations": [...], "respuesta": "42"}.

    Ejemplo:
        DatasetRefuerzo("datos/refuerzo.jsonl")[0]["respuesta"]
    """

    def __init__(self, ruta):
        """Abre el archivo de preguntas.

        Ejemplo:
            DatasetRefuerzo("datos/refuerzo.jsonl")
        """
        self.muestras = cargar_muestras(ruta)

    def __len__(self):
        """Número de preguntas.

        Ejemplo:
            len(dataset)
        """
        return len(self.muestras)

    def __getitem__(self, indice):
        """Devuelve una pregunta con su solución.

        Ejemplo:
            dataset[0]
        """
        return self.muestras[indice]


def penalizacion_repeticiones(texto: str, tamano: int = 3, maximo: float = 0.5) -> float:
    """Castigo (de 0 a maximo) por repetir los mismos grupos de palabras.

    Ejemplo:
        penalizacion_repeticiones("sí sí sí sí sí sí")  # 0.5
    """
    palabras = re.findall(r"\w+|[^\w\s]", texto.lower())
    grupos = [tuple(palabras[i:i + tamano]) for i in range(len(palabras) - tamano + 1)]
    if not grupos:
        return 0.0
    return min(maximo, (len(grupos) - len(set(grupos))) / len(grupos) * maximo * 2)


def recompensa(texto: str, solucion: str) -> float:
    """Puntúa una respuesta: +1 si acierta, -0.5 si no da ningún número.

    Esta regla es el "profesor". Cambiarla cambia lo que el modelo aprende.

    Ejemplo:
        recompensa("La respuesta es 7.", "7")  # 1.0
    """
    numero = ultimo_numero(separar_razonamiento(texto)[1])
    puntos = 1.0 if numero == solucion else (-0.5 if numero is None else 0.0)
    return puntos - penalizacion_repeticiones(texto)


def apilar(secuencias: list, relleno: int):
    """Junta listas de distinta longitud en una tabla, rellenando al final.

    Ejemplo:
        apilar([[1, 2], [3]], relleno=0)  # tensor([[1, 2], [3, 0]])
    """
    largo = max(len(secuencia) for secuencia in secuencias)
    return torch.tensor([secuencia + [relleno] * (largo - len(secuencia)) for secuencia in secuencias])


def muestrear_respuestas(modelo, tokenizador, ejemplo: dict, opciones) -> list:
    """El modelo contesta varias veces a la misma pregunta. Devuelve los intentos.

    Cada intento es un dict con "ids", "etiquetas" (solo se ve lo que escribió
    el modelo), "texto" y "recompensa".

    Ejemplo:
        intentos = muestrear_respuestas(modelo, tokenizador, ejemplo, args)
    """
    prompt = preparar_entrada(tokenizador, ejemplo["conversations"], opciones.max_len - opciones.max_respuesta)
    entrada = torch.tensor([prompt], device=next(modelo.parameters()).device)
    generadas = modelo.generar_varias(entrada, opciones.muestras, max_tokens=opciones.max_respuesta,
                                      temperatura=opciones.temperatura, top_p=0.95,
                                      id_fin=tokenizador.id_fin)
    intentos = []
    for nuevos in generadas:
        escritos = nuevos + [tokenizador.id_fin]
        texto = texto_generado(tokenizador, nuevos)
        intentos.append({"ids": prompt + escritos, "etiquetas": [-100] * len(prompt) + escritos,
                         "texto": texto, "recompensa": recompensa(texto, ejemplo["respuesta"])})
    return intentos


def puntuar_intentos(modelo, intentos: list, relleno: int, precision):
    """Probabilidad media (en logaritmo) que el modelo da a cada intento.

    Devuelve (media_por_intento, por_token, mascara).

    Ejemplo:
        medias, por_token, mascara = puntuar_intentos(modelo, intentos, 0, precision)
    """
    dispositivo = next(modelo.parameters()).device
    ids = apilar([intento["ids"] for intento in intentos], relleno).to(dispositivo)
    etiquetas = apilar([intento["etiquetas"] for intento in intentos], -100).to(dispositivo)
    por_token, mascara = log_probabilidades(modelo, ids, etiquetas, precision)
    return media_por_ejemplo(por_token, mascara), por_token, mascara


def distancia_a_referencia(por_token, por_token_ref, mascara):
    """Cuánto se está alejando el modelo de su versión original.

    Se usa como "correa": evita que, persiguiendo premios, olvide hablar bien.
    La diferencia se eleva al cuadrado para que alejarse en cualquier dirección
    cueste, y no alejarse no cueste nada.

    Ejemplo:
        distancia_a_referencia(por_token, por_token, mascara)  # 0
    """
    return media_por_ejemplo((por_token - por_token_ref) ** 2, mascara).mean()


def anadir_opciones_refuerzo(parser):
    """Opciones de consola comunes a PPO, GRPO y agentes.

    Ejemplo:
        anadir_opciones_refuerzo(parser)
    """
    parser.add_argument("--muestras", type=int, default=6, help="respuestas que se prueban por pregunta")
    parser.add_argument("--max_respuesta", type=int, default=64, help="tokens máximos de cada respuesta")
    parser.add_argument("--temperatura", type=float, default=0.8, help="variedad al probar respuestas")
    parser.add_argument("--coef_referencia", type=float, default=0.1,
                        help="fuerza de la correa hacia el modelo original")

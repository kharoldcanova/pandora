"""DPO (Direct Preference Optimization): enseñar qué respuesta se prefiere.

Cada ejemplo trae una respuesta elegida y otra rechazada. Se ajusta el modelo
para que la elegida se vuelva más probable y la rechazada menos, comparando
siempre con una copia congelada del modelo original (la referencia).

Adaptado de trainer/train_dpo.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/14-dpo.md
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from pandora.datos import cargar_muestras, codificar_conversacion
from pandora.modelo import log_probabilidades, media_por_ejemplo


class DatasetPreferencias(Dataset):
    """Pares {"chosen": conversación, "rejected": conversación}.

    Ejemplo:
        ids_si, etiquetas_si, ids_no, etiquetas_no = DatasetPreferencias(ruta, tokenizador)[0]
    """

    def __init__(self, ruta, tokenizador, max_len: int = 256):
        """Abre el archivo de pares.

        Ejemplo:
            DatasetPreferencias("datos/preferencias.jsonl", tokenizador)
        """
        self.tokenizador = tokenizador
        self.max_len = max_len
        self.muestras = cargar_muestras(ruta)

    def __len__(self):
        """Número de pares.

        Ejemplo:
            len(dataset)
        """
        return len(self.muestras)

    def __getitem__(self, indice):
        """Codifica las dos conversaciones de un par.

        Ejemplo:
            dataset[0]
        """
        par = self.muestras[indice]
        return (*codificar_conversacion(self.tokenizador, par["chosen"], self.max_len),
                *codificar_conversacion(self.tokenizador, par["rejected"], self.max_len))


def perdida_dpo(elegida, rechazada, elegida_ref, rechazada_ref, beta: float = 0.15):
    """Baja cuando el modelo prefiere la elegida más de lo que lo hacía la referencia.

    Recibe la log-probabilidad media de cada respuesta.

    Ejemplo:
        cero = torch.zeros(1)
        perdida_dpo(cero, cero, cero, cero)  # ln(2): todavía no ha cambiado nada
    """
    ventaja = (elegida - rechazada) - (elegida_ref - rechazada_ref)
    return -F.logsigmoid(beta * ventaja).mean()


def crear_perdida_dpo(referencia, beta: float = 0.15):
    """Crea la función de pérdida DPO para el bucle de entrenamiento.

    Ejemplo:
        entrenar(modelo, dataset, args, calcular_perdida=crear_perdida_dpo(referencia))
    """
    referencia.eval().requires_grad_(False)

    def calcular(modelo, lote, precision):
        """Puntúa las dos respuestas con el modelo y con la referencia.

        Ejemplo:
            perdida, metricas = calcular(modelo, lote, precision)
        """
        ids = torch.cat([lote[0], lote[2]])
        etiquetas = torch.cat([lote[1], lote[3]])
        referencia.to(ids.device)
        propias = media_por_ejemplo(*log_probabilidades(modelo, ids, etiquetas, precision))
        with torch.no_grad():
            fijas = media_por_ejemplo(*log_probabilidades(referencia, ids, etiquetas, precision))
        elegida, rechazada = propias.chunk(2)
        perdida = perdida_dpo(elegida, rechazada, *fijas.chunk(2), beta=beta)
        return perdida, {"prefiere_buena": (elegida > rechazada).float().mean().item()}

    return calcular

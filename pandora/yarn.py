"""YaRN: "estirar" las posiciones para leer textos más largos que los del entrenamiento.

RoPE marca la posición girando los vectores: unas partes giran deprisa (distinguen
palabras vecinas) y otras despacio (distinguen zonas lejanas). En textos más largos
de lo visto, las lentas llegan a ángulos desconocidos. YaRN las frena, sin tocar
las rápidas. No requiere volver a entrenar.

Adaptado de precompute_freqs_cis en model/model_minimind.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/18-yarn.md
"""
import math

import torch


def estirar_frecuencias(frecuencias, dim: int, base: float, factor: float, longitud_original: int,
                        beta_rapida: float = 32.0, beta_lenta: float = 1.0):
    """Divide por "factor" las frecuencias lentas, con una transición suave.

    Ejemplo:
        nuevas = estirar_frecuencias(frecuencias, dim=32, base=1e6, factor=4, longitud_original=512)
    """
    def indice(beta):
        """Calcula a partir de qué componente un giro es "lento" según beta.

        Ejemplo:
            indice(32.0)
        """
        return (dim * math.log(longitud_original / (beta * 2 * math.pi))) / (2 * math.log(base))

    inicio = max(math.floor(indice(beta_rapida)), 0)
    fin = min(math.ceil(indice(beta_lenta)), dim // 2 - 1)
    rampa = torch.clamp((torch.arange(dim // 2).float() - inicio) / max(fin - inicio, 0.001), 0, 1)
    return frecuencias * (1 - rampa + rampa / factor)

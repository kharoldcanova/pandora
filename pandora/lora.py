"""LoRA (Low-Rank Adaptation): especializar el modelo entrenando muy pocos números.

El modelo original se "congela" (no cambia). A algunas de sus tablas se les pegan
dos tablas diminutas, que son lo único que se entrena. El resultado se guarda en
un archivo pequeño, el "adaptador", que puedes poner y quitar.

Adaptado de model/model_lora.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/08-lora.md
"""
import torch
from torch import nn

CAPAS_ADAPTADAS = ("q_proj", "k_proj", "v_proj", "o_proj")  # las tablas de la atención


class CapaLoRA(nn.Module):
    """Una capa original congelada más una corrección pequeña que sí aprende.

    Ejemplo:
        capa = CapaLoRA(nn.Linear(256, 256, bias=False), rango=8)
    """

    def __init__(self, base: nn.Linear, rango: int = 8):
        """Crea las dos tablas pequeñas. "rango" es su ancho: más rango, más capacidad.

        La segunda empieza en ceros: al principio el modelo se comporta igual que antes.

        Ejemplo:
            CapaLoRA(capa_lineal, rango=16)
        """
        super().__init__()
        self.base = base
        self.rango = rango
        self.reducir = nn.Linear(base.in_features, rango, bias=False)
        self.ampliar = nn.Linear(rango, base.out_features, bias=False)
        nn.init.normal_(self.reducir.weight, std=0.02)
        nn.init.zeros_(self.ampliar.weight)
        self.to(base.weight.device, base.weight.dtype)

    def forward(self, estados):
        """Resultado original más la corrección.

        Ejemplo:
            salida = capa(estados)
        """
        return self.base(estados) + self.ampliar(self.reducir(estados))


def capas_lora(modelo) -> dict:
    """Devuelve las capas LoRA del modelo, por nombre.

    Ejemplo:
        len(capas_lora(modelo))  # 32 en un modelo de 8 capas
    """
    return {nombre: modulo for nombre, modulo in modelo.named_modules() if isinstance(modulo, CapaLoRA)}


def aplicar_lora(modelo, rango: int = 8):
    """Congela el modelo y añade LoRA a las tablas de atención.

    Ejemplo:
        aplicar_lora(modelo, rango=8)
    """
    modelo.requires_grad_(False)
    for bloque in modelo.bloques:
        for nombre in CAPAS_ADAPTADAS:
            setattr(bloque.atencion, nombre, CapaLoRA(getattr(bloque.atencion, nombre), rango))
    return modelo


def guardar_lora(modelo, ruta):
    """Guarda solo el adaptador (las tablas pequeñas).

    Ejemplo:
        guardar_lora(modelo, "salidas/pesos/lora.pth")
    """
    capas = capas_lora(modelo)
    pesos = {f"{nombre}.{parte}": getattr(capa, parte).weight.detach().cpu().clone()
             for nombre, capa in capas.items() for parte in ("reducir", "ampliar")}
    torch.save({"rango": next(iter(capas.values())).rango, "pesos": pesos}, ruta)


def cargar_lora(modelo, ruta):
    """Pone un adaptador guardado sobre un modelo sin LoRA.

    Ejemplo:
        cargar_lora(Pandora.cargar("salidas/pesos/chat.pth"), "salidas/pesos/lora.pth")
    """
    datos = torch.load(ruta, map_location="cpu")
    aplicar_lora(modelo, datos["rango"])
    capas = capas_lora(modelo)
    for clave, tensor in datos["pesos"].items():
        nombre, parte = clave.rsplit(".", 1)
        getattr(capas[nombre], parte).weight.data.copy_(tensor)
    return modelo


@torch.no_grad()
def fusionar_lora(modelo):
    """Suma la corrección a las tablas originales y deja un modelo normal.

    Ejemplo:
        fusionar_lora(modelo).guardar("salidas/pesos/chat_con_tema.pth")
    """
    for nombre, capa in capas_lora(modelo).items():
        capa.base.weight += (capa.ampliar.weight.float() @ capa.reducir.weight.float()).to(capa.base.weight.dtype)
        padre, atributo = nombre.rsplit(".", 1)
        setattr(modelo.get_submodule(padre), atributo, capa.base)
    return modelo

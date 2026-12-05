"""Registro de métricas: anotar cómo va un entrenamiento para poder compararlo.

Cada pocos pasos se guarda una línea en salidas/registros/<nombre>.jsonl. Con
esas líneas se dibuja una gráfica. Opcionalmente se envían también a "Weights &
Biases" (wandb), una página web que hace gráficas en directo.

¿Nuevo en el tema? Lee primero guia/07-registro.md
"""
from pathlib import Path

from pandora.jsonl import escribir_linea, leer_jsonl

COLORES = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


class Registro:
    """Anota métricas de un entrenamiento en un archivo (y en wandb si se pide).

    Ejemplo:
        registro = Registro(Path("salidas/registros/chat.jsonl"))
        registro.anotar({"paso": 100, "perdida": 4.2})
        registro.cerrar()
    """

    def __init__(self, ruta: Path, continuar: bool = False, usar_wandb: bool = False, ajustes: dict = None):
        """Abre el archivo. continuar=True añade al final en lugar de empezar de cero.

        Ejemplo:
            Registro(Path("salidas/registros/prueba.jsonl"), continuar=True)
        """
        ruta.parent.mkdir(parents=True, exist_ok=True)
        self.archivo = ruta.open("a" if continuar else "w", encoding="utf-8")
        self.wandb = None
        if usar_wandb:
            try:
                import wandb
            except ImportError as error:
                raise SystemExit("Falta wandb. Instálalo con: uv sync --extra wandb") from error
            self.wandb = wandb
            wandb.init(project="pandora", name=ruta.stem, config=ajustes)

    def anotar(self, metricas: dict):
        """Guarda una medición.

        Ejemplo:
            registro.anotar({"paso": 200, "perdida": 3.9})
        """
        escribir_linea(self.archivo, metricas)
        self.archivo.flush()
        if self.wandb:
            self.wandb.log(metricas)

    def cerrar(self):
        """Cierra el archivo (y la sesión de wandb).

        Ejemplo:
            registro.cerrar()
        """
        self.archivo.close()
        if self.wandb:
            self.wandb.finish()


def dibujar_grafica(rutas: list, metrica: str = "perdida", ancho: int = 900, alto: int = 450) -> str:
    """Crea una imagen SVG que compara una métrica de varios registros.

    Ejemplo:
        svg = dibujar_grafica([Path("salidas/registros/a.jsonl"), Path("salidas/registros/b.jsonl")])
        Path("comparacion.svg").write_text(svg)
    """
    series = []
    for ruta in rutas:
        puntos = [(dato["paso"], dato[metrica]) for dato in leer_jsonl(ruta) if metrica in dato]
        if puntos:
            series.append((Path(ruta).stem, puntos))
    if not series:
        raise ValueError(f"Ningún registro contiene la métrica '{metrica}'")
    todos = [punto for _, puntos in series for punto in puntos]
    paso_min, paso_max = min(p for p, _ in todos), max(p for p, _ in todos)
    valor_min, valor_max = min(v for _, v in todos), max(v for _, v in todos)
    margen = 60

    def coordenadas(paso, valor):
        """Convierte un (paso, valor) en un punto de la imagen.

        Ejemplo:
            coordenadas(100, 4.2)  # "250.0,180.5"
        """
        horizontal = margen + (paso - paso_min) / max(paso_max - paso_min, 1) * (ancho - 2 * margen)
        vertical = alto - margen - (valor - valor_min) / max(valor_max - valor_min, 1e-9) * (alto - 2 * margen)
        return f"{horizontal:.1f},{vertical:.1f}"

    partes = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{ancho}" height="{alto}" '
              f'font-family="sans-serif" font-size="13">', '<rect width="100%" height="100%" fill="white"/>',
              f'<path d="M{margen},{margen} V{alto - margen} H{ancho - margen}" stroke="black" fill="none"/>',
              f'<text x="{margen}" y="30">{metrica}</text>',
              f'<text x="5" y="{margen + 5}">{valor_max:.2f}</text>',
              f'<text x="5" y="{alto - margen}">{valor_min:.2f}</text>',
              f'<text x="{margen}" y="{alto - 25}">paso {paso_min}</text>',
              f'<text x="{ancho - margen - 70}" y="{alto - 25}">paso {paso_max}</text>']
    for numero, (nombre, puntos) in enumerate(series):
        color = COLORES[numero % len(COLORES)]
        linea = " ".join(coordenadas(paso, valor) for paso, valor in puntos)
        partes.append(f'<polyline points="{linea}" fill="none" stroke="{color}" stroke-width="2"/>')
        partes.append(f'<text x="{ancho - 250}" y="{30 + 18 * numero}" fill="{color}">{nombre}</text>')
    return "\n".join(partes + ["</svg>"])

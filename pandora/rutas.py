"""Rutas del proyecto en un solo lugar, para que todos los scripts usen las mismas."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DIR_DATOS = RAIZ / "datos"
DIR_SALIDAS = RAIZ / "salidas"                  # todo lo que genera el proyecto
DIR_PESOS = DIR_SALIDAS / "pesos"
DIR_CHECKPOINTS = DIR_SALIDAS / "checkpoints"
DIR_REGISTROS = DIR_SALIDAS / "registros"        # métricas de cada entrenamiento
DIR_EXPORTADOS = DIR_SALIDAS / "exportados"      # modelos convertidos a otros formatos

RUTA_TOKENIZADOR = DIR_SALIDAS / "tokenizador" / "tokenizer.json"
RUTA_PREENTRENAMIENTO = DIR_DATOS / "preentrenamiento.jsonl"
RUTA_CHAT = DIR_DATOS / "chat.jsonl"
RUTA_IDENTIDAD = DIR_DATOS / "identidad.jsonl"

# Datos de los temas avanzados (los crea scripts/preparar_datos_avanzados.py)
RUTA_RAZONAMIENTO = DIR_DATOS / "razonamiento.jsonl"
RUTA_PREFERENCIAS = DIR_DATOS / "preferencias.jsonl"
RUTA_REFUERZO = DIR_DATOS / "refuerzo.jsonl"
RUTA_HERRAMIENTAS = DIR_DATOS / "herramientas.jsonl"
RUTA_EXAMEN = DIR_DATOS / "refuerzo_examen.jsonl"
RUTA_TEMA_PROPIO = DIR_DATOS / "tema_propio.jsonl"   # tus ejemplos para LoRA
RUTA_CHARLAS_GENERADAS = DIR_DATOS / "charlas_generadas.jsonl"  # escritas por un modelo de Ollama (guia/23)

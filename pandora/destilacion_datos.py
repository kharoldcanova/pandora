"""Destilación de datos: un modelo grande escribe charlas para enseñar a Pandora.

La destilación del capítulo 13 copia las "opiniones" de un maestro palabra a
palabra. Aquí el maestro hace otra cosa: ESCRIBE conversaciones nuevas, y
Pandora aprende de ellas como de cualquier otro dato. Así se consigue la
variedad que las plantillas (pandora/charlas.py) no pueden dar.

El maestro es un modelo abierto que se ejecuta en tu ordenador con Ollama, un
programa que sirve modelos por una dirección local (http://localhost:11434).

¿Nuevo en el tema? Lee primero guia/23-destilacion-datos.md
"""
import json
import random
import urllib.request

from pandora.charlas import NOMBRES, elegir_nombre
from pandora.datos import es_conversacion_valida

URL_OLLAMA = "http://localhost:11434"

PERSONALIDAD = (
    "Pandora es un modelo de lenguaje pequeño que habla español. Es amable, curiosa y con algo de humor. "
    "Responde con frases cortas (1 a 3), a menudo devuelve una pregunta y recuerda lo que la persona dijo antes. "
    "Es honesta: es un programa, no tiene cuerpo, no come, no duerme ni tiene días; si no sabe algo, lo dice. "
    "No da datos dudosos ni consejos médicos o legales."
)

# Un ejemplo vale más que muchas reglas: los modelos pequeños imitan mejor lo que ven.
EJEMPLO = """{"mensajes": [
 {"rol": "usuario", "texto": "hola! hoy fui a correr por primera vez en meses"},
 {"rol": "pandora", "texto": "¡Hola! Qué bien, volver a empezar cuesta. ¿Cómo te sentiste?"},
 {"rol": "usuario", "texto": "Cansadísimo jaja, pero contento. Fui con mi perra Lola"},
 {"rol": "pandora", "texto": "¡Seguro que Lola lo disfrutó más que nadie! ¿Corre mucho?"},
 {"rol": "usuario", "texto": "Más que yo, eso seguro. Oye, ¿te acuerdas de cómo se llama mi perra?"},
 {"rol": "pandora", "texto": "¡Claro! Se llama Lola, tu compañera de carreras."}
]}"""

TEMAS = [
    "el trabajo", "los estudios", "un examen", "la familia", "los amigos", "una mascota", "la comida favorita",
    "cocinar algo", "una película", "una serie", "un libro", "la música", "un concierto", "un deporte",
    "el fútbol", "hacer ejercicio", "un viaje", "las vacaciones", "el fin de semana", "el clima",
    "un día de lluvia", "el café de la mañana", "dormir mal", "un sueño raro", "un cumpleaños",
    "una mudanza", "un videojuego", "aprender a programar", "aprender un idioma", "un pasatiempo nuevo",
    "dibujar", "las plantas", "el mar", "la montaña", "una ciudad", "el tráfico", "un día aburrido",
    "una buena noticia", "un mal día", "los nervios antes de algo importante", "un recuerdo de la infancia",
    "un chiste", "un dato curioso", "los ajolotes", "el espacio y las estrellas", "los dinosaurios",
    "qué es Pandora", "cómo aprende una inteligencia artificial", "un regalo", "las redes sociales",
    "ahorrar dinero", "una receta fácil", "el gimnasio", "una cita", "la escuela", "los hermanos",
    "una canción pegadiza", "el invierno", "el verano", "una tarde libre",
]
ANIMOS = ["alegría", "cansancio", "aburrimiento", "curiosidad", "algo de tristeza", "nervios", "calma",
          "entusiasmo", "prisa", "ganas de bromear"]
ESTILOS = [
    "escribe bien, con tildes y signos de puntuación",
    "escribe rápido desde el móvil: sin tildes, sin ¿ ni ¡ y casi todo en minúsculas",
    "escribe mensajes muy cortos, de dos o tres palabras",
    "escribe con algún emoji y expresiones como 'jaja'",
]

# Si el maestro se presenta con su verdadero nombre, la charla no sirve: Pandora diría que es él.
PROHIBIDAS = ["qwen", "alibaba", "openai", "chatgpt", "minicpm", "gemma", "llama", "como modelo de ia",
              "como inteligencia artificial desarrollada"]

ESQUEMA = {
    "type": "object",
    "properties": {"mensajes": {"type": "array", "items": {
        "type": "object",
        "properties": {"rol": {"type": "string", "enum": ["usuario", "pandora"]}, "texto": {"type": "string"}},
        "required": ["rol", "texto"]}}},
    "required": ["mensajes"],
}


def crear_encargo(azar: random.Random) -> dict:
    """Elige al azar de qué y cómo será la charla. Así cada una es distinta.

    Ejemplo:
        crear_encargo(random.Random(1))  # {"tema": "un viaje", "turnos": 4, ...}
    """
    return {"tema": azar.choice(TEMAS), "animo": azar.choice(ANIMOS), "estilo": azar.choice(ESTILOS),
            "nombre": elegir_nombre(azar, NOMBRES), "turnos": azar.randint(3, 6),
            "recordar": azar.random() < 0.3, "presentarse": azar.random() < 0.4}


def escribir_instrucciones(encargo: dict) -> str:
    """Convierte el encargo en el texto que se le pide al modelo maestro.

    Ejemplo:
        escribir_instrucciones(crear_encargo(random.Random(1)))
    """
    partes = [
        f"Escribe una charla casual en español entre una persona y Pandora. {PERSONALIDAD}",
        f"Tema: {encargo['tema']}. Estado de ánimo de la persona: {encargo['animo']}. "
        f"Cómo escribe la persona: {encargo['estilo']}.",
        f"La charla tiene exactamente {encargo['turnos']} mensajes de la persona, cada uno seguido de la "
        "respuesta de Pandora. Empieza la persona y el ÚLTIMO mensaje es siempre de Pandora.",
        "Pandora responde a lo que la persona acaba de decir, sin cambiar de tema.",
    ]
    if encargo["tema"] in ("los ajolotes", "qué es Pandora", "una mascota"):
        partes.append("Si sale el tema, la mascota de Pandora es un ajolote llamado Pixel.")
    if encargo["presentarse"]:
        partes.append(f"En algún momento la persona dice que se llama {encargo['nombre']}, "
                      "y Pandora usa ese nombre más adelante.")
    if encargo["recordar"]:
        partes.append("Al principio la persona cuenta un detalle concreto (un nombre, un lugar, una comida...). "
                      "En su último mensaje ES LA PERSONA quien pregunta '¿te acuerdas de...?', "
                      "y Pandora responde con ese detalle exacto.")
    partes.append("Habla de forma natural, como en un chat real. No pongas nombres de modelos ni de empresas.")
    partes.append(f"Ejemplo del formato y del tono (no copies su tema):\n{EJEMPLO}")
    return "\n".join(partes)


def pedir_a_ollama(modelo: str, instrucciones: str, temperatura: float = 0.9, url: str = URL_OLLAMA) -> str:
    """Envía las instrucciones al modelo de Ollama y devuelve su respuesta (texto JSON).

    "format" obliga al modelo a contestar con la forma de ESQUEMA, y "think": False
    le pide que no escriba su razonamiento previo, que aquí no hace falta.

    Ejemplo:
        pedir_a_ollama("qwen3:4b", "Escribe una charla...")  # '{"mensajes": [...]}'
    """
    cuerpo = {"model": modelo, "stream": False, "think": False, "format": ESQUEMA,
              "messages": [{"role": "user", "content": instrucciones}],
              "options": {"temperature": temperatura, "num_ctx": 4096}}
    peticion = urllib.request.Request(f"{url}/api/chat", data=json.dumps(cuerpo).encode(),
                                      headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(peticion, timeout=300) as respuesta:
        return json.loads(respuesta.read())["message"]["content"]


def convertir_respuesta(texto: str):
    """Pasa la respuesta del maestro al formato de Pandora. Devuelve None si no sirve.

    Se descarta si no es JSON, si no alterna bien los turnos o si el maestro se
    delata con su nombre real. Si termina con un mensaje del usuario, se recorta.

    Ejemplo:
        convertir_respuesta('{"mensajes": [{"rol": "usuario", "texto": "hola"},'
                            ' {"rol": "pandora", "texto": "¡Hola!"}]}')
        # [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "¡Hola!"}]
    """
    try:
        mensajes = json.loads(texto)["mensajes"]
        conversacion = [{"role": "user" if mensaje["rol"] == "usuario" else "assistant",
                         "content": mensaje["texto"].strip()} for mensaje in mensajes]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None
    # Error frecuente del maestro: terminar con un mensaje de la persona sin respuesta.
    # Se quita ese mensaje sobrante en lugar de tirar la charla entera.
    if conversacion and conversacion[-1]["role"] == "user":
        conversacion = conversacion[:-1]
    junto = " ".join(mensaje["content"] for mensaje in conversacion).lower()
    if not es_conversacion_valida(conversacion) or any(palabra in junto for palabra in PROHIBIDAS):
        return None
    return conversacion


def generar_charla(modelo: str, semilla: int, url: str = URL_OLLAMA):
    """Genera una charla completa con el maestro. Devuelve None si salió mal.

    Cada número de semilla produce siempre el mismo encargo, así se puede
    continuar una generación cortada sin repetir temas.

    Ejemplo:
        generar_charla("qwen3:4b", semilla=7)
    """
    instrucciones = escribir_instrucciones(crear_encargo(random.Random(semilla)))
    return convertir_respuesta(pedir_a_ollama(modelo, instrucciones, url=url))

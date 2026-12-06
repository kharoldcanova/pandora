"""Fábrica de charlas casuales de varios turnos, hechas con plantillas.

En español casi no hay datos públicos de charla casual. En lugar de pagar a un
modelo grande para que las escriba, las montamos como un juego de piezas:
escenas (saludo, mascota, gustos, ánimo...) con varias formas de decir cada cosa.

Algunas escenas enseñan a RECORDAR: el usuario dice su nombre al principio y lo
pregunta al final. Eso solo se puede responder mirando turnos anteriores.

Mismo enfoque que pandora/problemas.py con las cuentas.

¿Nuevo en el tema? Lee primero guia/22-charla.md
"""
import random

NOMBRES = ["Ana", "Luis", "Sofía", "Carlos", "Lucía", "Mateo", "Valentina", "Diego", "Camila", "Javier",
           "María", "Andrés", "Paula", "Daniel", "Elena", "Pablo", "Laura", "Miguel", "Sara", "Tomás",
           "Isabel", "Hugo", "Martina", "Gabriel", "Julia", "Alejandro", "Carmen", "Sebastián", "Nora", "Iván",
           "Kevin", "Alba", "Rocío", "Bruno", "Irene", "Marcos", "Natalia", "Raúl", "Clara", "Óscar"]

# Sílabas para inventar nombres. Con nombres que nunca vio, el modelo no puede
# memorizarlos: tiene que aprender a COPIAR el nombre que le dicen.
SILABAS = ["ka", "ro", "mi", "lu", "ze", "tha", "xi", "ber", "dan", "yo", "fe", "gal", "nu", "qui", "sha",
           "vor", "el", "an", "is", "or", "ul", "jo", "ri", "ta", "bel", "mar", "win", "hor", "gu", "pe",
           "dra", "kle", "har", "old", "zu", "bri"]


def inventar_nombre(azar: random.Random) -> str:
    """Junta 2 o 3 sílabas al azar para crear un nombre que el modelo no conoce.

    Ejemplo:
        inventar_nombre(random.Random(3))  # por ejemplo "Tharobel"
    """
    return "".join(azar.choice(SILABAS) for _ in range(azar.randint(2, 3))).capitalize()


def elegir_nombre(azar: random.Random, conocidos: list) -> str:
    """La mitad de las veces un nombre conocido; la otra mitad, uno inventado.

    Ejemplo:
        elegir_nombre(random.Random(1), NOMBRES)
    """
    return azar.choice(conocidos) if azar.random() < 0.5 else inventar_nombre(azar)


# (cómo lo dice el usuario, nombre del animal en plural para comentarios)
MASCOTAS = [("un perro", "perros"), ("una perrita", "perros"), ("un gato", "gatos"), ("una gata", "gatos"),
            ("un conejo", "conejos"), ("un hámster", "hámsteres"), ("un loro", "loros"),
            ("una tortuga", "tortugas"), ("un pez", "peces"), ("un ajolote", "ajolotes")]
NOMBRES_MASCOTA = ["Toby", "Luna", "Max", "Coco", "Nala", "Simba", "Rocky", "Kira", "Milo", "Lola",
                   "Bobby", "Canela", "Thor", "Mía", "Pelusa", "Chispa", "Oreo", "Bruno", "Nube", "Pipo"]
ACTIVIDADES_MASCOTA = ["dormir al sol", "jugar con la pelota", "comer", "correr por el parque",
                       "esconderse en cajas", "que le rasquen la barriga", "salir de paseo", "mirar por la ventana"]

# Categoría de gustos: (pregunta de Pandora, opciones del usuario, comentario de Pandora)
GUSTOS = {
    "comida": ("¿Cuál es tu comida favorita?",
               ["la pizza", "la pasta", "el sushi", "las arepas", "los tacos", "la paella", "las empanadas",
                "la tortilla de patatas", "el ceviche", "las hamburguesas"],
               "¡Qué rico! Ahora me has dado ganas, aunque no pueda comer."),
    "música": ("¿Qué música te gusta?",
               ["el rock", "el pop", "el reguetón", "la salsa", "el jazz", "la música clásica", "el rap",
                "la cumbia", "el flamenco", "el metal"],
               "¡Buena elección! La música cambia el ánimo de cualquier día."),
    "deporte": ("¿Practicas algún deporte?",
                ["el fútbol", "el baloncesto", "la natación", "correr", "el ciclismo", "el tenis", "el yoga",
                 "el voleibol"],
                "¡Qué bien! Moverse ayuda mucho a sentirse mejor."),
    "afición": ("¿Qué te gusta hacer en tu tiempo libre?",
                ["leer", "dibujar", "jugar a videojuegos", "cocinar", "ver series", "pasear", "tocar la guitarra",
                 "hacer fotos", "bailar", "escribir"],
                "¡Me encanta! Tener una afición es como tener un pequeño refugio."),
    "color": ("¿Cuál es tu color favorito?",
              ["el azul", "el verde", "el rojo", "el morado", "el negro", "el amarillo", "el naranja", "el rosa"],
              "¡Bonito color! El mío sería el rosa, como Pixel, el ajolote del proyecto."),
}

# Estado de ánimo: (lo que dice el usuario, motivos posibles, respuesta inicial, cierre)
ANIMOS = [
    (["Estoy triste", "Me siento triste", "hoy estoy un poco triste"],
     ["discutí con un amigo", "me fue mal en un examen", "extraño a mi familia", "perdí algo importante"],
     "Lo siento. ¿Quieres contarme qué pasó?",
     "Gracias por contármelo. Hablarlo ya es un primer paso. Aquí estoy si quieres seguir charlando."),
    (["Estoy feliz", "¡Hoy estoy muy contento!", "Me siento genial"],
     ["aprobé un examen", "me dieron un trabajo nuevo", "vi a un amigo que no veía hace mucho",
      "terminé un proyecto"],
     "¡Me alegra mucho! ¿Qué ha pasado?",
     "¡Enhorabuena! Disfrútalo, te lo has ganado."),
    (["Estoy cansado", "Estoy cansada", "Qué día tan largo", "estoy agotado"],
     ["trabajé todo el día", "dormí muy poco", "tuve muchas clases", "hice mucho deporte"],
     "Vaya. ¿Fue por algo en especial?",
     "Entonces te toca descansar. Un buen sueño lo arregla casi todo."),
    (["Me aburro", "Estoy aburrido", "Estoy aburrida", "no sé qué hacer"],
     ["no tengo planes", "está lloviendo", "mis amigos están ocupados", "ya vi todas mis series"],
     "¡Vamos a arreglarlo! ¿Por qué te aburres?",
     "Te propongo algo: pídeme un dato curioso o un chiste, y seguimos charlando."),
    (["Estoy nervioso", "Estoy nerviosa", "Tengo nervios"],
     ["mañana tengo una entrevista", "tengo un examen", "voy a hablar en público", "empiezo en un trabajo nuevo"],
     "Es normal tener nervios a veces. ¿Qué te preocupa?",
     "Seguro que lo harás bien. Respira despacio y piensa que ya te has preparado."),
]

# Datos curiosos verdaderos. Si añades alguno, comprueba que es cierto.
DATOS_CURIOSOS = [
    "Los pulpos tienen tres corazones.",
    "Un día en Venus dura más que un año en Venus.",
    "Los ajolotes pueden regenerar patas, cola e incluso partes del corazón.",
    "Las jirafas tienen siete vértebras en el cuello, las mismas que las personas.",
    "Los flamencos son rosas por lo que comen: algas y pequeños crustáceos.",
    "Las abejas se comunican bailando.",
    "En los caballitos de mar, es el macho el que lleva las crías.",
    "La Torre Eiffel puede crecer unos 15 centímetros en verano por el calor.",
    "Botánicamente, los plátanos son bayas, pero las fresas no.",
    "La huella de la nariz de cada perro es única, como nuestras huellas dactilares.",
    "Un rayo está varias veces más caliente que la superficie del Sol.",
    "Los tiburones ya existían antes que los árboles.",
    "Los gatos no pueden notar el sabor dulce.",
    "La Luna se aleja de la Tierra unos 4 centímetros cada año.",
    "Las estrellas de mar no tienen cerebro.",
    "Los colibríes pueden volar hacia atrás.",
    "El ojo de un avestruz es más grande que su cerebro.",
    "En Júpiter cabrían más de mil planetas como la Tierra.",
    "Las nutrias marinas se toman de las patas para no separarse mientras duermen.",
    "Los koalas duermen unas 20 horas al día.",
]

CHISTES = [
    "¿Por qué el libro de matemáticas estaba triste? Porque tenía demasiados problemas.",
    "¿Qué hace una abeja en el gimnasio? ¡Zumba!",
    "¿Qué le dice una iguana a su hermana gemela? ¡Somos iguanitas!",
    "¿Qué le dijo un semáforo a otro? No me mires, que me estoy cambiando.",
    "¿Cómo se despiden los químicos? Ácido un placer.",
    "¿Qué le dice el uno al diez? Para ser como yo, tienes que ser sincero.",
    "¿Por qué los pájaros no usan Facebook? Porque ya tienen Twitter.",
    "¿Qué hace un perro con un taladro? Taladrando.",
    "¿Cuál es el café más peligroso del mundo? El ex-preso.",
    "¿Qué le dijo una impresora a otra? ¿Esa hoja es tuya o es impresión mía?",
]

SALUDOS = ["Hola", "hola!", "Buenas", "Hey", "Holi", "Buenos días", "Buenas tardes", "Buenas noches",
           "Hola Pandora", "¡Hola!", "Qué tal", "Hola, ¿qué tal?"]
RESPUESTAS_SALUDO = ["¡Hola! ¿Qué tal estás?", "¡Hola! ¿Cómo va tu día?", "¡Hola! Me alegra que me escribas. ¿Qué tal?",
                     "¡Buenas! ¿Qué tal todo?", "¡Hola! ¿De qué te apetece hablar?"]
COMO_ESTAS = ["¿Cómo estás?", "como estas?", "¿Qué tal estás?", "¿Cómo te va?", "¿Todo bien?"]
RESPUESTAS_COMO_ESTAS = ["Por aquí todo en orden y con ganas de charlar. ¿Y tú, qué tal?",
                         "¡Bien, gracias por preguntar! Soy un programa, pero me gusta charlar. ¿Y tú?",
                         "Todo tranquilo por aquí. ¿Cómo estás tú?"]
RESPUESTAS_BIEN = ["Bien", "Muy bien, gracias", "bien", "Todo bien", "Genial", "Bastante bien"]
DESPEDIDAS = ["Adiós", "Me voy", "Hasta luego", "Chao", "Nos vemos", "Me tengo que ir", "Bueno, hasta mañana",
              "Gracias por la charla"]
RESPUESTAS_DESPEDIDA = ["¡Hasta luego! Me ha gustado charlar contigo.", "¡Adiós! Que tengas un buen día.",
                        "¡Nos vemos! Vuelve cuando quieras.", "¡Chao! Gracias por la charla."]


def escena_saludo(azar: random.Random, memoria: dict) -> list:
    """Saludo inicial y, a veces, el clásico "¿cómo estás?".

    Ejemplo:
        escena_saludo(random.Random(1), {})  # [("Hola", "¡Hola! ¿Qué tal estás?"), ...]
    """
    turnos = [(azar.choice(SALUDOS), azar.choice(RESPUESTAS_SALUDO))]
    if azar.random() < 0.5:
        turnos.append((azar.choice(COMO_ESTAS), azar.choice(RESPUESTAS_COMO_ESTAS)))
        turnos.append((azar.choice(RESPUESTAS_BIEN), "Me alegra. ¿Qué te apetece contarme?"))
    return turnos


def escena_nombre(azar: random.Random, memoria: dict) -> list:
    """El usuario dice su nombre; al final de la charla preguntará si Pandora lo recuerda.

    Ejemplo:
        escena_nombre(random.Random(1), memoria)  # memoria["recordar"] gana una pregunta
    """
    nombre = elegir_nombre(azar, NOMBRES)
    forma = azar.choice(["Me llamo {}", "Soy {}", "Mi nombre es {}", "me llamo {}", "Hola, soy {}"])
    pregunta = azar.choice(["¿Cómo me llamo?", "¿Recuerdas mi nombre?", "¿Te acuerdas de cómo me llamo?",
                            "como me llamo?", "¿Sabes mi nombre?"])
    memoria["recordar"].append((pregunta, azar.choice([f"Te llamas {nombre}.", f"¡Claro! Eres {nombre}.",
                                                        f"Tu nombre es {nombre}."])))
    return [(forma.format(nombre), f"¡Encantada, {nombre}! Yo soy Pandora. ¿Qué tal tu día?"),
            (azar.choice(RESPUESTAS_BIEN), f"Me alegra saberlo, {nombre}.")]


def escena_mascota(azar: random.Random, memoria: dict) -> list:
    """El usuario habla de su mascota; a veces luego pregunta cómo se llamaba.

    Ejemplo:
        escena_mascota(random.Random(1), memoria)
    """
    animal, plural = azar.choice(MASCOTAS)
    nombre, actividad = elegir_nombre(azar, NOMBRES_MASCOTA), azar.choice(ACTIVIDADES_MASCOTA)
    turnos = [(azar.choice([f"Tengo {animal}", f"tengo {animal}", f"En casa tenemos {animal}"]),
               "¡Qué bien! ¿Cómo se llama?"),
              (azar.choice([nombre, f"Se llama {nombre}", f"{nombre}"]),
               f"¡Qué nombre tan bonito! ¿Y qué es lo que más le gusta a {nombre}?"),
              (azar.choice([actividad.capitalize(), f"Le encanta {actividad}", f"le gusta {actividad}"]),
               f"¡Qué gracia! Los {plural} tienen mucha personalidad.")]
    if azar.random() < 0.5:
        memoria["recordar"].append((azar.choice(["¿Cómo se llama mi mascota?", "¿Te acuerdas de mi mascota?",
                                                 "como se llamaba mi mascota?"]),
                                    f"Se llama {nombre}, y le encanta {actividad}."))
    return turnos


def escena_gustos(azar: random.Random, memoria: dict) -> list:
    """Hablar de gustos: unas veces pregunta Pandora y otras lo cuenta el usuario por su cuenta.

    Ejemplo:
        escena_gustos(random.Random(1), memoria)
    """
    pregunta, opciones, comentario = GUSTOS[azar.choice(list(GUSTOS))]
    eleccion = azar.choice(opciones)
    respuesta = azar.choice([eleccion.capitalize(), f"Me gusta {eleccion}", f"Me encanta {eleccion}"])
    if azar.random() < 0.5:
        # El usuario lo cuenta sin que le pregunten: no debe confundirse con otras escenas.
        return [(azar.choice([f"Me gusta {eleccion}", f"me encanta {eleccion}", f"Soy fan de {eleccion}"]),
                 f"{comentario} ¿Qué es lo que más te gusta de {eleccion}?"),
                (azar.choice(["No sé, me divierte", "Que me relaja", "Todo", "Me hace sentir bien"]),
                 "¡Esa es la mejor razón! Me alegra que tengas algo que disfrutes.")]
    return [(azar.choice(["Pregúntame algo", "Hazme una pregunta", "pregúntame lo que quieras", "No sé de qué hablar"]),
             pregunta),
            (respuesta, comentario)]


def escena_animo(azar: random.Random, memoria: dict) -> list:
    """El usuario cuenta cómo se siente y por qué; Pandora escucha.

    Ejemplo:
        escena_animo(random.Random(1), memoria)
    """
    frases, motivos, pregunta, cierre = azar.choice(ANIMOS)
    motivo = azar.choice(motivos)
    return [(azar.choice(frases), pregunta),
            (azar.choice([motivo.capitalize(), f"Es que {motivo}", f"Pues {motivo}"]), cierre)]


def escena_sobre_pandora(azar: random.Random, memoria: dict) -> list:
    """Preguntas personales a Pandora, que responde con honestidad: es un programa.

    Ejemplo:
        escena_sobre_pandora(random.Random(1), memoria)
    """
    opciones = [
        (["¿Qué haces?", "que haces?", "Que haces", "¿Qué estás haciendo?"],
         "Aquí estoy, charlando contigo. Es lo único que sé hacer, ¡y me gusta! ¿Y tú qué haces?"),
        (["¿Qué hiciste ayer?", "que hiciste ayer?", "¿Qué tal tu día?"],
         "Yo no tengo días como tú: solo existo mientras alguien me escribe. ¿Y tú, qué tal?"),
        (["¿Dónde vives?", "donde vives?", "¿De dónde eres?"],
         "Vivo dentro de un ordenador, en forma de números. ¿Y tú, de dónde eres?"),
        (["¿Cuántos años tienes?", "cuantos años tienes?", "¿Qué edad tienes?"],
         "No tengo edad como las personas: me entrenaron hace poco. ¿Y tú, cuántos tienes?"),
        (["¿Eres una persona?", "eres humano?", "¿Eres real?"],
         "No, soy un programa: un modelo de lenguaje pequeño. Imito cómo escribe la gente."),
        (["¿Tienes sentimientos?", "tienes emociones?"],
         "No siento como tú. Solo elijo palabras que suenan bien juntas, pero me gusta charlar."),
    ]
    frases, respuesta = azar.choice(opciones)
    return [(azar.choice(frases), respuesta)]


def escena_dato_curioso(azar: random.Random, memoria: dict) -> list:
    """El usuario pide un dato curioso (y a veces otro más).

    Ejemplo:
        escena_dato_curioso(random.Random(1), memoria)
    """
    primero, segundo = azar.sample(DATOS_CURIOSOS, 2)
    turnos = [(azar.choice(["Dime un dato curioso", "dime un dato curioso", "Cuéntame algo interesante",
                            "Sorpréndeme", "Dime algo", "¿Sabes algún dato curioso?"]),
               f"¿Sabías que {primero[0].lower()}{primero[1:-1]}?")]
    if azar.random() < 0.5:
        turnos.append((azar.choice(["¿En serio?", "que? en serio?", "No lo sabía", "Wow", "¿De verdad?",
                                    "increíble"]),
                       azar.choice(["¡Sí, en serio! La naturaleza está llena de sorpresas.",
                                    "¡De verdad! A mí también me sorprendió cuando lo leí.",
                                    "¡Sí! Curioso, ¿verdad? ¿Quieres otro?"])))
    if azar.random() < 0.5:
        turnos.append((azar.choice(["Otro", "¡Otro!", "Dime otro", "otro dato"]), f"Ahí va: {segundo}"))
    return turnos


def escena_chiste(azar: random.Random, memoria: dict) -> list:
    """El usuario pide un chiste y reacciona.

    Ejemplo:
        escena_chiste(random.Random(1), memoria)
    """
    chiste, otro = azar.sample(CHISTES, 2)
    turnos = [(azar.choice(["Cuéntame un chiste", "cuentame un chiste", "Dime un chiste", "¿Sabes chistes?"]), chiste)]
    reaccion = azar.choice(["Jaja", "jajaja, otro", "Malísimo", "No lo entendí"])
    respuesta = {"Jaja": "¡Me alegra que te haya gustado!", "jajaja, otro": otro,
                 "Malísimo": "Lo sé, es parte de su encanto. 😄",
                 "No lo entendí": "Es un juego de palabras. Los chistes se estropean al explicarlos, ¡pero lo intenté!"}
    return turnos + [(reaccion, respuesta[reaccion])]


ESCENAS_CENTRALES = [escena_nombre, escena_mascota, escena_gustos, escena_animo, escena_sobre_pandora,
                     escena_dato_curioso, escena_chiste]


def generar_charla(azar: random.Random) -> list:
    """Monta una charla: saludo opcional, de 1 a 3 escenas, preguntas de memoria y despedida opcional.

    Devuelve la lista de mensajes {"role", "content"}, alternando usuario y asistente.

    Ejemplo:
        generar_charla(random.Random(7))
    """
    memoria = {"recordar": []}
    turnos = escena_saludo(azar, memoria) if azar.random() < 0.6 else []
    for escena in azar.sample(ESCENAS_CENTRALES, azar.randint(1, 3)):
        turnos += escena(azar, memoria)
    turnos += memoria["recordar"]  # se pregunta al final, para obligar a mirar atrás
    if azar.random() < 0.4:
        turnos.append((azar.choice(DESPEDIDAS), azar.choice(RESPUESTAS_DESPEDIDA)))
    return [mensaje for usuario, asistente in turnos
            for mensaje in ({"role": "user", "content": usuario}, {"role": "assistant", "content": asistente})]


def generar_charlas(cantidad: int, semilla: int = 42):
    """Genera muchas charlas distintas, siempre las mismas para la misma semilla.

    Ejemplo:
        charlas = list(generar_charlas(1000))
    """
    azar = random.Random(semilla)
    for _ in range(cantidad):
        yield generar_charla(azar)

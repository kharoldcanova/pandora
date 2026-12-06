# 22. Un compañero de charla

## Para qué sirve

Después del [capítulo 5](05-chat.md), Pandora respondía preguntas tipo examen, pero charlar se le daba mal:

```
Tú: que haces
Pandora: ¡Hola! ¿En qué puedo ayudarte hoy?

Tú: me llamo Kevin  …  Tú: como me llamo?
Pandora: Claro, aquí tienes: 🍕
```

Este capítulo arregla eso **sin hacer el modelo más grande**: solo cambiando con qué datos aprende a conversar.

## Qué estaba fallando

**1. Memorizaba en lugar de generalizar.** Con "¿Qué haces?" escrito igual que en sus ejemplos respondía bien. Con "que haces", sin tildes ni "¿", se perdía. Para el modelo son **tokens distintos**: una frase que nunca vio.

**2. Casi no había charla.** De 85.000 conversaciones, menos del 10 % eran charla casual. En español casi no hay datos públicos de este tipo.

**3. Nada le enseñaba a recordar.** Ninguna conversación le pedía usar algo dicho antes, como el nombre del usuario.

## Las tres soluciones

### 1. Escritura informal

Al entrenar, a cada mensaje del usuario se le quitan a veces (un 30 %) las tildes, los "¿¡" y las mayúsculas:

```
"¿Qué haces?"  →  "que haces?"
```

Así aprende que las dos formas significan lo mismo. Las respuestas de Pandora no se tocan: queremos que ella sí escriba bien.

Cambiar los ejemplos un poco para que el modelo vea más variedad se llama **aumento de datos**.

### 2. Charlas hechas con plantillas

En lugar de pagar a un modelo grande para que escriba charlas, se montan como un juego de piezas. Cada **escena** es una situación con varias formas de decir cada cosa: saludo, mascota, gustos, estado de ánimo, preguntas sobre Pandora, datos curiosos y chistes.

```
Tú: Tengo un perro              ← "Tengo {mascota}", con 10 animales
P:  ¡Qué bien! ¿Cómo se llama?
Tú: Se llama Rocky              ← 20 nombres posibles
P:  ¡Qué nombre tan bonito! ¿Y qué es lo que más le gusta a Rocky?
...
Tú: ¿Cómo se llama mi mascota?  ← la pregunta de memoria va al final
P:  Se llama Rocky, y le encanta correr.
```

La pregunta de memoria se hace **al final de la charla**, después de otras escenas. Así el modelo no puede acertar copiando la línea anterior: tiene que mirar varios turnos atrás.

Una **plantilla** es un texto con huecos que se rellenan al azar. Con unas pocas plantillas salen 15.000 charlas distintas.

Los datos curiosos son todos **verdaderos**: si el modelo los repite, que al menos no se invente nada.

### 3. Menos preguntas tipo examen

Las preguntas de Alpaca ahora cuentan la mitad, y las charlas casuales de SmolTalk se repiten 5 veces. La charla pasó de menos del 10 % a cerca del 28 % de los datos.

## Cómo hacerlo

No hace falta repetir el preentrenamiento: solo el ajuste de chat.

```bash
uv run scripts/preparar_datos.py --solo chat
uv run scripts/entrenar_chat.py --desde salidas/pesos/preentrenado_3e.pth --nombre chat_charla --compilar
uv run scripts/chatear.py --pesos salidas/pesos/chat_charla.pth --temperatura 0.3
```

El ajuste tarda unos 50 minutos con `--compilar` en una RTX 3050. `chatear.py` recuerda por defecto los 3 últimos intercambios; sin eso, no podría seguir la conversación.

## Qué esperar (resultado real)

Las mismas frases, antes y después, con temperatura 0,3:

| Tú escribes | Antes | Después |
|---|---|---|
| que haces | "¡Hola! ¿En qué puedo ayudarte hoy?" | "Aquí estoy, charlando contigo. Es lo único que sé hacer, ¡y me gusta! ¿Y tú qué haces?" |
| dime un dato curioso | "Hola, ¿cómo estás?" | "¿Sabías que los flamencos son rosas por lo que comen: algas y pequeños crustáceos?" |
| Mi nombre es Laura | "Laura es una actriz, cantante y compositora estadounidense." | "¡Encantada, Laura! Yo soy Pandora. ¿Qué tal tu día?" |
| … ¿Recuerdas mi nombre? | "No, no. Es una actriz…" | "Tu nombre es Laura." |

**Ahora recuerda lo que le dices y entiende la escritura informal.**

Pero las plantillas tienen un límite claro:

```
Tú: Me gusta el futbol
P:  ¡Qué bien! ¿Cómo se llama?        ← usa la escena de la mascota

Tú: Como estas?
P:  Aquí estoy, charlando contigo...  ← la confunde con "que haces"
```

Fuera de las situaciones que ensayó, elige la más parecida. Las plantillas enseñan muy bien **pocas** cosas; para que charle de cualquier tema haría falta más variedad. Un camino es que un modelo abierto mucho mayor escriba miles de charlas distintas (destilación de datos).

## En el código

- [pandora/charlas.py](../pandora/charlas.py): las escenas y `generar_charla`, que las combina.
- [pandora/datos.py](../pandora/datos.py): `informalizar` y `variar_escritura`.
- [scripts/preparar_datos.py](../scripts/preparar_datos.py): `FUENTES_CHAT` dice cuánto pesa cada fuente.

## Pruébalo tú

Añade una escena nueva en `pandora/charlas.py`, por ejemplo sobre deportes o viajes, y súmala a `ESCENAS_CENTRALES`. Luego repite los tres comandos y comprueba si Pandora ya responde bien a "Me gusta el fútbol".

## Lo aprendiste cuando

Sabes explicar por qué "que haces" y "¿Qué haces?" son distintos para el modelo, y por qué la pregunta de memoria va al final de la charla.

Has llegado al final. Vuelve a [empezar aquí](00-empieza-aqui.md) o repasa el [glosario](glosario.md).

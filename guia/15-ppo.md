# 15. PPO: aprender con premios

## Para qué sirve

Hasta aquí el modelo copiaba o comparaba respuestas ya escritas. En el **aprendizaje por refuerzo** escribe las suyas y recibe un premio o un castigo.

Como adiestrar a un perro: no le explicas cómo sentarse; premias cuando lo hace.

La **recompensa** es la nota. Aquí es una regla que puedes leer:

| Situación | Puntos |
|---|---|
| acierta la cuenta | +1 |
| no da ningún número | −0,5 |
| repite las mismas palabras | resta hasta 0,5 |

MiniMind pone la nota con otro modelo de IA. Aquí se usa una regla para que se entienda.

## Cómo lo hace PPO

Usa dos modelos:

- El **actor** escribe respuestas.
- El **crítico** intenta adivinar qué nota sacará el actor.

Si la respuesta saca **más** de lo esperado, se refuerza. Si saca menos, se debilita.

**PPO** (*Proximal Policy Optimization*) significa, en sencillo, "mejorar con pasos cortos": cada cambio tiene un **recorte** (un tope). Además hay una **correa**: un castigo por alejarse mucho del modelo original, para que no olvide hablar.

## Qué le aporta al modelo

Puede aprender cosas que se pueden **puntuar** aunque nadie escriba la respuesta modelo.

## Cómo usarlo

Parte del modelo que razona ([capítulo 12](12-razonamiento.md)). Un modelo que nunca acierta no recibe premios y no aprende nada.

```bash
uv run scripts/entrenar_ppo.py --desde salidas/pesos/razonamiento.pth --max_pasos 300
uv run scripts/evaluar_razonamiento.py --pesos salidas/pesos/ppo.pth --cantidad 500
uv run scripts/graficar.py ppo --metrica recompensa
```

Usa `--max_pasos`: sin él serían unos 10.000 pasos, quizá más de una hora.

## Qué esperar (resultado real)

Partiendo de 44,7 % de aciertos, con 300 pasos:

| `--lr` | Aciertos después |
|---|---|
| `5e-6` (por defecto) | 40,5 % |
| `2e-5` | 22,5 % |

**No mejoró.** Con correcciones grandes, empeoró mucho. El refuerzo es delicado y necesita muchos más intentos.

Para saber que el código aprende, hay una prueba automática: en un caso controlado, lo premiado se vuelve más probable.

Ocupa más memoria: actor y crítico suman 16,7 millones de parámetros.

## Opciones

| Opción | En sencillo |
|---|---|
| `--muestras` | intentos por pregunta |
| `--recorte` | tope de cada cambio |
| `--reutilizar` | cuántas veces se aprovecha cada tanda de intentos |
| `--coef_referencia` | fuerza de la correa |
| `--temperatura` | variedad de los intentos |

## En el código

[pandora/refuerzo.py](../pandora/refuerzo.py) (piezas comunes), [pandora/ppo.py](../pandora/ppo.py) y [scripts/entrenar_ppo.py](../scripts/entrenar_ppo.py).

Para comparar con el original de MiniMind (comentado en chino): [train_ppo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_ppo.py).

## Lo aprendiste cuando

Explicas para qué sirven el actor, el crítico, el recorte y la correa.

Siguiente: [16. GRPO](16-grpo.md)

# 21. La forma del modelo: ¿ancho o profundo?

## Para qué sirve

Con los mismos parámetros se pueden construir modelos de formas distintas:

- **Ancho:** pocas capas, cada una con fichas grandes (más números por token).
- **Profundo:** muchas capas, cada una con fichas pequeñas.

Es como repartir 100 ladrillos: puedes hacer un muro bajo y largo o una torre alta y estrecha. Los ladrillos son los mismos; la forma cambia lo que se puede construir.

Un estudio de Meta con modelos pequeños (MobileLLM, 2024) vio que, con el mismo tamaño, **los profundos y estrechos razonaban mejor**. ¿Pasa lo mismo con Pandora? Este capítulo enseña a comprobarlo en lugar de creérselo.

## Cómo se compara de forma justa

Si cambias varias cosas a la vez, no sabrás cuál causó la diferencia. Por eso las tres formas tienen:

- casi los mismos parámetros (unos 8,4 millones),
- los mismos datos, en el mismo orden (misma semilla),
- los mismos pasos de entrenamiento.

Solo cambian `--hidden_size` (el ancho) y `--num_capas`.

Además, el examen se hace con **textos que ningún modelo leyó**. Si se midiera con textos ya leídos, ganaría el que mejor memoriza, no el que mejor aprende. Como las tres formas se cortan a los 3000 pasos de una época de 21.215, los textos del final de esa época no los vio ninguna. A esa capacidad de acertar con textos nuevos se le llama **generalizar**.

## Cómo hacerlo

Entrena las tres formas (unos 10 minutos cada una con `--compilar` en una RTX 3050):

```bash
uv run scripts/preentrenar.py --nombre forma_256x8  --hidden_size 256 --num_capas 8  --max_pasos 3000 --compilar
uv run scripts/preentrenar.py --nombre forma_192x15 --hidden_size 192 --num_capas 15 --max_pasos 3000 --compilar
uv run scripts/preentrenar.py --nombre forma_128x34 --hidden_size 128 --num_capas 34 --max_pasos 3000 --compilar
```

Y ponles el mismo examen:

```bash
uv run scripts/comparar_modelos.py salidas/pesos/forma_256x8.pth salidas/pesos/forma_192x15.pth salidas/pesos/forma_128x34.pth
```

El número de **cabezas de atención** se ajusta solo: una por cada 32 números de ancho. Así ninguna cabeza se queda diminuta al estrechar el modelo.

## Qué esperar (resultado real)

Pérdida con 2000 textos no vistos (más baja es mejor):

| Forma | Capas × ancho | Pérdida | Velocidad al entrenar |
|---|---|---|---|
| Ancha (la de siempre) | 8 × 256 | **3,646** | 100.000 tokens/s |
| Intermedia | 15 × 192 | 3,715 | 82.000 tokens/s |
| Estrecha | 34 × 128 | 3,891 | 61.000 tokens/s |

**Con este tamaño, ganó la forma ancha**, y además es la más rápida. La idea del estudio no se cumplió aquí. Hay tres motivos probables:

- **Otra escala.** El estudio usó modelos de 125 a 350 millones de parámetros. Con 8 millones, una ficha de 128 números es demasiado pequeña para describir bien cada token, y apilar más capas no lo compensa.
- **Las capas van en fila.** La tarjeta gráfica debe terminar una capa antes de empezar la siguiente. Con capas pequeñas pasa más tiempo esperando que calculando.
- **Pocos pasos.** A veces los modelos profundos arrancan más despacio y alcanzan a los anchos más tarde. Comprobarlo exigiría entrenamientos largos, y la diferencia actual es grande.

La lección: **una idea que funciona en modelos grandes no tiene por qué funcionar en el tuyo. Mídela.**

## Cuidado con el examen

Solo es justo entre modelos entrenados igual. Si comparas con `salidas/pesos/preentrenado.pth`, que completó la época entera, ese modelo **sí leyó** los textos del examen y saldrá mejor de lo que es.

## En el código

- [pandora/entrenamiento.py](../pandora/entrenamiento.py): `orden_de_epoca` (en qué orden se leen los textos), `ejemplos_no_vistos` (cuáles forman el examen) y `perdida_media` (la nota).
- [pandora/modelo.py](../pandora/modelo.py): `Configuracion` calcula las cabezas según el ancho.
- [scripts/comparar_modelos.py](../scripts/comparar_modelos.py): la tabla y las frases de prueba.

## Lo aprendiste cuando

Sabes explicar por qué el examen usa textos no leídos, y por qué hay que cambiar una sola cosa cada vez.

Has llegado al final. Vuelve a [empezar aquí](00-empieza-aqui.md) o repasa el [glosario](glosario.md).

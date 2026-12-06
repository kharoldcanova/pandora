# 0. Empieza aquí

No necesitas saber nada de inteligencia artificial para leer esto.

## ¿Qué vamos a construir?

Un **modelo de lenguaje**: un programa que adivina cómo continúa un texto.

El teclado de tu móvil hace algo parecido cuando te sugiere la siguiente palabra. Si escribes "Buenos", sugiere "días". Pandora hace lo mismo, una y otra vez, y así va escribiendo frases enteras.

Nadie le escribe las reglas del español. El programa **aprende** leyendo muchísimo texto.

## ¿Cómo aprende?

Imagina un juego de tapar palabras:

1. Tomas una frase real: "La capital de España es Madrid".
2. Tapas el final: "La capital de España es ___".
3. El programa adivina. Al principio dice cualquier cosa, por ejemplo "zapato".
4. Le enseñas la respuesta correcta.
5. El programa se ajusta un poquito para fallar menos la próxima vez.

Esto se repite millones de veces. A eso se le llama **entrenar**.

Lo que el programa ajusta son números, llamados **parámetros**. Piensa en millones de perillas. Pandora tiene unos 8,3 millones.

## El camino completo

Es como enseñar a una persona que no sabe nada:

| Paso | Como si... | Archivo que ejecutas | Capítulo |
|---|---|---|---|
| 1. Datos | reunieras los libros para estudiar | `scripts/preparar_datos.py` | [1](01-datos.md) |
| 2. Tokenizador | le enseñaras a partir el texto en trozos | `scripts/entrenar_tokenizador.py` | [2](02-tokenizador.md) |
| (el modelo) | el "cerebro" que va a aprender | no se ejecuta solo | [3](03-modelo.md) |
| 3. Preentrenamiento | leyera muchísimo para aprender el idioma | `scripts/preentrenar.py` | [4](04-entrenamiento.md) |
| 4. Ajuste de chat | practicara cómo responder preguntas | `scripts/entrenar_chat.py` | [5](05-chat.md) |
| 5. Conversar | hablaras con él | `scripts/chatear.py` | [5](05-chat.md) |
| (extra) Optimizaciones | aprendieras a estudiar más rápido | no se ejecuta solo | [6](06-optimizaciones.md) |

## Temas avanzados

Cuando el camino básico te funcione, sigue con estos.

**Por partes.** Avanza una etapa cada vez. Si cambias varias cosas a la vez, no sabrás cuál mejoró o rompió el modelo. Cada capítulo termina con "Lo aprendiste cuando", para saber si puedes pasar al siguiente.

| Etapa | Capítulos | Antes necesitas | Cómo agruparlos |
|---|---|---|---|
| 0. Lo esencial | 1 a 6 | nada | en orden |
| 1. Medir y especializar | 7 y 8 | etapa 0 | de uno en uno |
| 2. Usar tu modelo | 9, 10 y 11 | etapa 0 (la web usa el servidor) | pueden ir juntos |
| 3. Mejorar respuestas | 12, 13, 14 y 22 | un modelo de chat; el 14 usa los datos del 12 | de uno en uno |
| 4. Refuerzo y agentes | 15, 16 y 17 | capítulos 12 y 14 | 15 y 16 seguidos; 17 al final |
| 5. Arquitectura y escala | 18 a 21 | etapa 0 | sueltos, según tu interés |

La etapa 4 es la más difícil.


| Capítulo | Para qué sirve | Qué le aporta al modelo |
|---|---|---|
| [7. Registro](07-registro.md) | anotar y dibujar cómo va el entrenamiento | te deja comparar experimentos |
| [8. LoRA](08-lora.md) | enseñar un tema propio | conocimiento nuevo en un archivo pequeño que se quita y se pone |
| [9. Conversión](09-conversion.md) | usar el modelo en otras herramientas | puede salir de este proyecto |
| [10. Servidor API](10-servidor-api.md) | que otros programas le pregunten | se conecta con otras cosas |
| [11. Web demo](11-web.md) | chatear en el navegador | una cara visible |
| [12. Razonamiento](12-razonamiento.md) | escribir los pasos antes de responder | más aciertos en cuentas |
| [13. Destilación](13-destilacion.md) | aprender de un modelo mayor | mejor aprendizaje sin crecer (por comprobar) |
| [14. DPO](14-dpo.md) | enseñar qué respuesta se prefiere | inclina sus gustos |
| [15. PPO](15-ppo.md) | aprender con premios y un crítico | aprende de lo que se puede puntuar |
| [16. GRPO](16-grpo.md) | premios comparando intentos | lo mismo, con menos piezas |
| [17. Agentes](17-agentes.md) | usar herramientas | delega las cuentas y acierta casi siempre |
| [18. YaRN](18-yarn.md) | textos más largos | los aguanta algo mejor |
| [19. MoE](19-moe.md) | repartir el trabajo entre expertos | más capacidad, más memoria |
| [20. Varias tarjetas](20-varias-gpu.md) | entrenar en equipo | lo mismo en menos tiempo |
| [21. Forma del modelo](21-forma-del-modelo.md) | comparar modelos anchos y profundos con un examen justo | saber qué forma le conviene |
| [22. Charla](22-charla.md) | charlas con plantillas y escritura informal | charla, recuerda tu nombre y entiende si escribes sin tildes |

Si quieres ver los diagramas del proyecto original, están en la [carpeta de imágenes de MiniMind](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/images).

## Antes de empezar

La **terminal** es una ventana donde escribes órdenes. En VS Code se abre con el menú *Terminal → New Terminal*.

Los comandos de esta guía se escriben ahí, dentro de la carpeta del proyecto, y se ejecutan con la tecla Enter.

`uv` es la herramienta que instala lo que el proyecto necesita. Este comando se ejecuta una vez:

```bash
uv sync
```

Y este comprueba que todo está bien. Debe terminar diciendo `22 passed`:

```bash
uv run pytest
```

## Cómo leer esta guía

Ve en orden. Lee un capítulo, ejecuta su comando y mira qué ocurre. No hace falta entender el código a la primera.

Si ves una palabra rara, búscala en el [glosario](glosario.md).

Siguiente: [1. Los datos](01-datos.md)

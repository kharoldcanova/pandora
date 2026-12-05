# 17. Herramientas y agentes: pedir ayuda

## Para qué sirve

Tu modelo calcula mal. Una calculadora no. Una **herramienta** es un programa al que el modelo puede pedir ayuda.

El modelo no ejecuta nada. Solo escribe una petición:

```
Tú:          ¿Cuánto es 47 más 38?
Pandora:     <tool_call>{"name": "calculadora", "arguments": {"expresion": "47 + 38"}}</tool_call>
Herramienta: 85
Pandora:     La respuesta es 85.
```

Nuestro programa lee la petición, hace la cuenta y le devuelve el resultado. Un **agente** es un modelo que repite este ciclo hasta tener la respuesta.

## Qué le aporta al modelo

Es la mejora más grande de toda la guía:

| Modelo | Aciertos en cuentas nuevas |
|---|---|
| razona solo | unos 45 % |
| usa la calculadora | 98-99 % |

No se volvió más listo en cuentas. Aprendió a **delegar**, que es mucho más fácil.

## Cómo usarlo

Con los datos del [capítulo 12](12-razonamiento.md):

```bash
uv run scripts/entrenar_chat.py --datos datos/herramientas.jsonl --desde salidas/pesos/chat.pth \
  --nombre agente --max_len 128 --batch_size 64 --acumulacion 1 --lr 5e-4 --epocas 4 --compilar
uv run scripts/agente.py
uv run scripts/agente.py --evaluar 500
```

## Refuerzo para agentes

Después se puede aplicar GRPO ([capítulo 16](16-grpo.md)) a la conversación completa. Se premia acertar, y un poco haber usado bien la herramienta.

```bash
uv run scripts/entrenar_agente.py --max_pasos 40
uv run scripts/agente.py --pesos salidas/pesos/agente_rl.pth --evaluar 500
```

En la prueba (40 pasos) siguió en 98 %: ya había poco que mejorar.

## Seguridad

Lo que escribe un modelo es imprevisible. Por eso:

- Solo funcionan las herramientas de una lista: `calculadora` y `fecha_actual`.
- La calculadora solo admite números y `+ - * /`. No ejecuta código.

Si añades una herramienta que borre archivos o envíe mensajes, pide confirmación antes.

El modelo solo practicó con la calculadora. La fecha está disponible, pero no aprendió a pedirla.

## En el código

[pandora/herramientas.py](../pandora/herramientas.py), [scripts/agente.py](../scripts/agente.py) y [scripts/entrenar_agente.py](../scripts/entrenar_agente.py).

Para comparar con el original de MiniMind (comentado en chino): [train_agent.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_agent.py), [rollout_engine.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/rollout_engine.py), [eval_toolcall.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/scripts/eval_toolcall.py).

## Lo aprendiste cuando

El modelo llama bien a la calculadora y explicas quién hace la cuenta de verdad.

Siguiente: [18. YaRN](18-yarn.md)

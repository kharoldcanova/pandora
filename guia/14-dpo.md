# 14. DPO: enseñar preferencias

## Para qué sirve

Hasta ahora enseñamos "responde así". **DPO** enseña "esto está mejor que aquello".

Cada ejemplo trae una pregunta y dos respuestas:

| | Respuesta a "¿Cuánto es 7 más 5?" |
|---|---|
| elegida | La respuesta es 12. |
| rechazada | La respuesta es 11. |

El modelo hace que la elegida sea más probable y la rechazada menos.

Para no desviarse demasiado, se compara con una copia congelada del modelo del principio, la **referencia**.

## Qué le aporta al modelo

Inclina sus gustos. Los asistentes comerciales usan técnicas así para preferir respuestas útiles y evitar las malas.

## Cómo usarlo

Necesitas los datos del [capítulo 12](12-razonamiento.md) y su modelo `directo`:

```bash
uv run scripts/entrenar_dpo.py --desde salidas/pesos/directo.pth --max_pasos 200
uv run scripts/evaluar_razonamiento.py --pesos salidas/pesos/dpo.pth --cantidad 500
```

En pantalla, `prefiere_buena` indica en qué parte de los pares da más probabilidad a la correcta. `0.5` es como lanzar una moneda.

## Qué esperar (resultado real)

Con 200 pasos:

- `prefiere_buena` llegó a cerca de **0,88**.
- Los aciertos en el examen **no mejoraron**: 23,5 % frente a 26,5 % de partida.

Es una lección importante: distinguir la buena entre dos opciones no es lo mismo que saber escribirla.

## Opciones

| Opción | En sencillo |
|---|---|
| `--beta` | cuánto aprieta la preferencia |
| `--datos` | tus propios pares, con las claves `chosen` y `rejected` |

## En el código

[pandora/dpo.py](../pandora/dpo.py) y [scripts/entrenar_dpo.py](../scripts/entrenar_dpo.py).

Para comparar con el original de MiniMind (comentado en chino): [train_dpo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_dpo.py).

## Lo aprendiste cuando

Explicas qué intenta bajar el error de DPO y por qué `prefiere_buena` puede subir sin que suban los aciertos.

Siguiente: [15. PPO](15-ppo.md)

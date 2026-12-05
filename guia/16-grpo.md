# 16. GRPO: premios comparando con el grupo

## Para qué sirve

Hace lo mismo que PPO, pero **sin crítico**.

Para cada pregunta, el modelo escribe varios intentos. Cada uno se compara con la **media** del grupo:

| Intento | Nota | Frente a la media (0,33) | Qué pasa |
|---|---|---|---|
| "La respuesta es 85." | 1 | mejor | se refuerza |
| "La respuesta es 75." | 0 | peor | se debilita |
| "La respuesta es 86." | 0 | peor | se debilita |

Es como corregir con la nota media de la clase, sin necesitar un profesor que estime lo que cada uno debería sacar.

## Qué le aporta al modelo

Lo mismo que PPO con menos memoria y menos piezas: un modelo en vez de dos.

Si todos los intentos sacan la misma nota, no hay nada que aprender de esa pregunta.

## Cómo usarlo

```bash
uv run scripts/entrenar_grpo.py --desde salidas/pesos/razonamiento.pth --max_pasos 300
uv run scripts/evaluar_razonamiento.py --pesos salidas/pesos/grpo.pth --cantidad 500
uv run scripts/graficar.py grpo --metrica recompensa
```

## Qué esperar (resultado real)

Partiendo de 44,7 % de aciertos, con 300 pasos:

| `--lr` | Aciertos después |
|---|---|
| `5e-6` (por defecto) | 45,7 % |
| `2e-5` | 39,3 % |

45,7 % frente a 44,7 % **no es una mejora demostrada**: es una diferencia de 5 preguntas.

Con **1.500 pasos** (y `--lr 5e-6`) llegó a **47,0 %**: unas 11 preguntas más que al empezar, de 481. Apunta en la buena dirección, pero sigue siendo poco y fue un solo intento. Repetir un examen de este tamaño con otro modelo parecido puede variar en unos pocos puntos por puro azar.

## PPO y GRPO, lado a lado

| | PPO | GRPO |
|---|---|---|
| ¿Con qué compara la nota? | con lo que predijo el crítico | con la media de sus intentos |
| Modelos en memoria que aprenden | 2 | 1 |
| Aprovecha cada intento | varias veces | una vez |

## En el código

[pandora/grpo.py](../pandora/grpo.py) y [scripts/entrenar_grpo.py](../scripts/entrenar_grpo.py).

Para comparar con el original de MiniMind (comentado en chino): [train_grpo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_grpo.py).

## Lo aprendiste cuando

Explicas en qué se diferencia de PPO sin mirar la tabla.

Siguiente: [17. Agentes](17-agentes.md)

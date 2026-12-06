# Glosario

| Palabra | En sencillo |
|---|---|
| Actor y crítico | en PPO, el modelo que responde y el que adivina su nota |
| Acumulación de gradiente | juntar varios lotes pequeños antes de corregir, para gastar menos memoria |
| Adaptador | archivo pequeño con lo aprendido mediante LoRA |
| Agente | modelo que usa herramientas, paso a paso, hasta responder |
| Alucinación | cuando el modelo escribe con seguridad algo falso o inventado |
| API | acuerdo sobre cómo un programa le pide cosas a otro |
| Aprendizaje por refuerzo | aprender probando y recibiendo premios o castigos |
| Atención | la parte del modelo que decide en qué palabras anteriores fijarse |
| Aumento de datos | cambiar un poco los ejemplos (por ejemplo, quitar tildes) para que el modelo vea más variedad |
| BPE | método para crear trozos de texto pegando las letras que más aparecen juntas |
| Caché KV | apuntes que el modelo guarda al escribir para no releer todo |
| Capa o bloque | una "ronda de pensamiento" del modelo; Pandora tiene 8 |
| Checkpoint | partida guardada del entrenamiento, para continuar después |
| Compilar | preparar de antemano las órdenes para que se ejecuten más rápido |
| Congelar | impedir que unos parámetros cambien al entrenar |
| Dataset | colección de ejemplos para aprender |
| Destilación | un modelo pequeño aprende imitando a uno mayor |
| DistributedDataParallel | pieza de PyTorch que sincroniza varias copias que entrenan |
| Divergencia KL | medida de lo distintas que son dos opiniones sobre probabilidades |
| DPO | enseñar con pares: esta respuesta es mejor que aquella |
| Embedding | lista de números que describe un token |
| Enrutador | parte de MoE que decide qué experto atiende cada token |
| Escalador | ajuste que evita que números muy pequeños se pierdan al usar *float16* |
| Etiqueta `<think>` | marca que rodea el razonamiento escrito por el modelo |
| Experto | cada una de las redes entre las que se reparte el trabajo en MoE |
| Época | una vuelta completa a todos los ejemplos |
| Feed-forward | parte que procesa cada token por separado |
| Flash Attention | versión muy afinada del cálculo de atención |
| Generalizar | acertar con textos nuevos, no solo con los que ya leyó |
| GPU | tarjeta gráfica; hace muchas cuentas a la vez |
| Gradiente | indica hacia dónde ajustar cada parámetro para fallar menos |
| Grouped Query Attention | varias cabezas de atención comparten apuntes, y se ahorra memoria |
| GRPO | refuerzo que compara cada intento con la media de sus compañeros |
| Herramienta | programa al que el modelo puede pedir ayuda |
| HTTP | el idioma con el que se comunican las páginas web |
| Hugging Face | web donde se comparten modelos y datos |
| ID | el número asignado a un token |
| JSON | formato de texto con nombres y valores |
| JSONL | archivo de texto con un ejemplo por línea |
| Learning rate (lr) | tamaño de cada corrección |
| Logits | puntuaciones que el modelo da a cada posible token siguiente |
| LoRA | enseñar algo nuevo ajustando muy pocos números |
| Lote (batch) | grupo de ejemplos que se miran a la vez |
| Maestro y alumno | en destilación, el modelo que enseña y el que aprende |
| Media precisión (float16) | escribir cada número ocupando la mitad |
| Memorizar | repetir lo visto palabra por palabra sin saber aplicarlo a casos nuevos; lo contrario de generalizar |
| Métrica | número que mide algo del entrenamiento |
| Modelo de lenguaje | programa que predice cómo continúa un texto |
| MoE | mezcla de expertos: varias redes y un enrutador que elige |
| Optimización | truco para ir más rápido o gastar menos memoria |
| Optimizador | la parte que aplica las correcciones a los parámetros |
| Parámetro | uno de los números que el modelo ajusta al aprender |
| Pesos | los parámetros aprendidos, guardados en un archivo |
| Pesos compartidos | usar la misma tabla de números para dos tareas |
| Pérdida (loss) | medida del error; cuanto más baja, mejor |
| Pérdida auxiliar | castigo extra que empuja a MoE a repartir el trabajo |
| Plantilla | texto con huecos que se rellenan al azar para crear muchos ejemplos |
| PPO | refuerzo con actor, crítico y cambios limitados |
| Precisión mixta | combinar números cortos y largos al calcular |
| Preentrenamiento | primera fase: leer mucho para aprender el idioma |
| Puerto | número de puerta por la que escucha un programa |
| Recompensa | la nota que recibe una respuesta en el refuerzo |
| Recorte | tope al tamaño de cada cambio en PPO |
| Referencia | copia congelada del modelo, para no alejarse demasiado |
| Registro | archivo donde se anotan las métricas |
| Relleno | huecos añadidos para que todos los ejemplos midan lo mismo |
| RoPE | técnica para indicar la posición de cada token |
| Safetensors | formato de archivo que solo guarda números, sin programas |
| Servidor | programa que espera peticiones y las responde |
| SFT | segunda fase: practicar respuestas |
| Streaming | recibir la respuesta poco a poco, según se genera |
| SVG | formato de imagen hecho con texto |
| Temperatura | cuánto se arriesga el modelo al elegir la siguiente palabra |
| Token | trozo de texto: una palabra, parte de ella o un signo |
| Tokenizador | programa que convierte texto en números y al revés |
| Tokens por segundo (tok/s) | velocidad: trozos de texto procesados cada segundo |
| torchrun | programa que abre una copia del entrenamiento por tarjeta |
| Transformer | el diseño de modelo que usa Pandora (y los grandes asistentes) |
| transformers | librería muy usada para cargar modelos |
| Turno | una pregunta del usuario y la respuesta del modelo; una charla tiene varios |
| Vocabulario | todos los tokens que el modelo conoce |
| wandb | página web que dibuja gráficas del entrenamiento |
| YaRN | truco para leer textos más largos que los del entrenamiento |

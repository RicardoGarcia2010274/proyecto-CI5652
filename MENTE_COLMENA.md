# Heurística de la mente colmena

Este documento describe cómo funciona la configuración **Mente colmena híbrida** registrada en `main.py` y cómo está implementada la búsqueda NSP (*Neural Shell Projection*) en `assignment_4/colmena.py`. La explicación se centra en el problema de coloración de grafos y en los valores que usa actualmente el proyecto.

## Problema que resuelve

Una coloración asigna un color a cada vértice de un grafo. Es válida si los extremos de cada arista tienen colores distintos. El objetivo es encontrar una coloración válida que use la menor cantidad de colores posible.

Para una cantidad fija `k` de colores, la heurística mide el costo como el número de aristas monocromáticas. Un costo de `0` significa que la coloración es válida con `k` colores. La búsqueda híbrida intenta reducir `k` gradualmente y conserva siempre la mejor solución encontrada.

## Resumen del algoritmo híbrido

La función `neural_shell_search` de `main.py` combina tres técnicas:

1. **DSatur crea la solución inicial.** Se usa como solución de referencia (*incumbent*). Los colores se compactan para que sus identificadores sean consecutivos.
2. **Tabú intenta mejorar la referencia.** `tabu_search_ia` hace una búsqueda descendente, probando cantidades de colores cada vez menores. Si encuentra una solución con menos colores, esta reemplaza la referencia.
3. **NSP prueba un color menos.** Se proyecta la mejor coloración a `k - 1` colores. Los vértices cuyo color quedó fuera del rango permitido se recolorean, prefiriendo un color con pocos vecinos del mismo color. Se prueban varios reinicios. Si NSP encuentra una solución sin conflictos, se guarda y el proceso vuelve a intentar con un color menos. Si no lo logra, termina esta fase heurística.
4. **La búsqueda exacta aprovecha el tiempo reservado.** `exact_k_coloring` intenta encontrar una coloración con un color menos, guiándose por una proyección de la mejor solución. Si encuentra una, se vuelve a intentar con menos colores. Si no retorna una solución, la función termina y devuelve la mejor coloración conocida.

En la proyección, el primer intento procesa los vértices fuera de rango por grado descendente (desempate por identificador); los reinicios siguientes los procesan en orden aleatorio. Cada uno recibe el color que minimiza los conflictos con los vértices ya proyectados, con desempate aleatorio. En ciertos reinicios también se perturba una pequeña fracción de vértices para diversificar la búsqueda.

### Selección de la fase Tabú

El presupuesto de Tabú se ajusta al tamaño del grafo:

| Tamaño del grafo | Iteraciones (`max_iter`) | Reinicios por `k` | Pruebas Tabú |
|---|---:|---:|---:|
| Hasta 300 vértices | 5000 | 5 | 2 |
| Más de 300 vértices | 1000 | 2 | 1 |

Cada prueba recibe una semilla aleatoria. La función comprueba el plazo externo antes de iniciar una prueba, pero `tabu_search_ia` no recibe ese plazo; por eso una prueba ya iniciada no se interrumpe por su cuenta. El ejecutor del benchmark sí puede detener el proceso al alcanzar el timeout global.

## Cómo funciona NSP

La clase `NeuralShellColoring` trabaja con una cantidad fija `k` de colores y una coloración compartida. Los **Shells** no son poblaciones independientes: se turnan para explorar cambios sobre ese mismo estado y comparten la memoria y la política aprendida.

### 1. Inicialización

La clase normaliza el grafo, incorpora vértices aislados cuando puede identificarlos y calcula los conflictos. Si se proporciona `initial_coloring`, la utiliza; de lo contrario, asigna colores aleatorios. En la búsqueda híbrida siempre se proporciona la proyección de la mejor solución.

Se crean Shells situados en vértices conflictivos. Cada uno guarda las firmas de coloraciones fallidas que conoce y sus acciones recientes.

### 2. Elegir y aplicar un movimiento

Un movimiento consiste en cambiar el color de un vértice conflictivo. Para cada color alternativo, NSP calcula señales locales:

- Cuántos conflictos elimina el cambio, normalizado por el grado del vértice.
- Cuántos conflictos tendría ese vértice con el nuevo color.
- La memoria acumulada para ese par vértice-color.
- Si el movimiento cambia el color actual.

Esas señales forman un vector de características. Una política lineal compartida las convierte en una puntuación: normalmente se elige la acción con mayor puntuación; con probabilidad `exploration_rate`, se elige una candidata al azar para explorar. Los movimientos tabú se descartan salvo que permitan superar el mejor costo global (criterio de aspiración). Si todas las opciones están temporalmente bloqueadas, se consideran las que vencen primero.

Después del movimiento, la política se actualiza en línea con la mejora local observada. Los pesos iniciales son `[0, 1, 0.25, 0.1, 0]`; la actualización es un paso LMS normalizado y los pesos se limitan al intervalo `[-5, 5]`.

### 3. Memoria, fallos y estancamiento

- **Memoria `M`:** refuerza el color elegido y penaliza alternativas asociadas a movimientos peores o coloraciones fallidas.
- **Tabú:** bloquea temporalmente la reversión de un movimiento reciente.
- **Coloración fallida:** si un Shell termina su turno y todavía hay conflictos, la coloración completa se registra para no repetirla. Su firma se comparte con los otros Shells y sus pares vértice-color reciben una penalización de memoria. Si el turno no mejoró el costo respecto de su inicio, las acciones recientes también reciben una señal negativa de aprendizaje.
- **Parásito:** si pasan varios ciclos sin mejorar el mejor costo, se elige un vértice conflictivo y se perturba su vecindad de radio BFS `parasite_radius`: se penaliza el color actual en la memoria y se asignan colores alternativos al azar.

Las perturbaciones pueden empeorar la coloración actual; el mejor estado histórico se conserva por separado.

## Parámetros de `neural_shell_search`

La configuración activa en `build_solver_configs()` pasa explícitamente estos valores:

| Parámetro | Valor | Función |
|---|---:|---|
| `graph` | Grafo de la instancia | Grafo que se coloreará. |
| `max_iterations` | `500` | Presupuesto de iteraciones NSP para cada objetivo `k`. Se reparte entre los reinicios: con 3 reinicios, cada uno recibe `ceil(500 / 3) = 167` iteraciones como máximo. |
| `restarts_per_k` | `3` | Intentos de NSP para cada cantidad de colores objetivo. El primer intento usa una proyección ordenada; los siguientes diversifican la inicialización. |
| `exact_seconds` | `20.0` | Presupuesto máximo que se reserva para la etapa exacta. |
| `deadline` | Lo entrega el ejecutor | Plazo absoluto opcional, medido con `time.perf_counter()`. Si existe, se resta primero el presupuesto exacto disponible y el resto limita NSP. |
| `on_best` | Callback interno | Publica cada nueva mejor solución para que el ejecutor pueda recuperarla incluso si vence el timeout. |

`max_iterations`, `restarts_per_k` y `exact_seconds` se validan al inicio: los dos primeros deben ser positivos y el último no puede ser negativo.

**Importante sobre el tiempo:** sin `deadline`, `exact_seconds` limita solamente la etapa exacta; no impone un límite temporal a las fases DSatur, Tabú o NSP. En el benchmark, el proceso completo tiene además un timeout externo. Si la etapa exacta no encuentra una solución antes de su plazo, un resultado `None` no demuestra que esa cantidad de colores sea imposible: la función híbrida simplemente deja de probar objetivos menores.

## Parámetros internos de `NeuralShellColoring`

La configuración de `main.py` no pasa argumentos adicionales al constructor; por tanto, usa estos valores predeterminados:

| Parámetro | Predeterminado | Efecto |
|---|---:|---|
| `graph` | — | Grafo de entrada (`Graph`, diccionario de adyacencia o grafo compatible con la interfaz de NetworkX). |
| `k` | — | Cantidad fija de colores para esta ejecución NSP. |
| `shell_count` | `5` | Cantidad de Shells que se turnan. |
| `shell_budget` | `15` | Máximo de movimientos explorados por Shell en cada turno. |
| `max_stagnation` | `25` | Ciclos sin mejorar antes de activar el parásito. |
| `parasite_radius` | `3` | Radio BFS de la vecindad que se perturba. |
| `reward` | `1.0` | Refuerzo de memoria para el color elegido. |
| `penalty` | `0.25` | Penalización de memoria para colores asociados a retrocesos o fallos. |
| `learning_rate` | `0.1` | Magnitud de las actualizaciones de la política compartida. |
| `exploration_rate` | `0.33` | Probabilidad de elegir aleatoriamente entre movimientos candidatos. |
| `death_penalty` | `0.2` | Señal negativa para las acciones recientes cuando un Shell termina sin mejorar. |
| `tabu_tenure` | `13` | Número de pasos durante los que se bloquea una reversión reciente. |
| `seed` | `None` | Semilla opcional del generador aleatorio interno de NSP. |
| `initial_coloring` | `None` | Coloración inicial opcional; debe asignar a cada vértice un color entre `0` y `k - 1`. |

`solve()` también acepta `max_iterations` (predeterminado `1000`) y un `deadline` opcional. En la configuración híbrida, `main.py` pasa el presupuesto calculado para cada reinicio y el plazo de NSP.

## Pseudocódigo orientativo

```text
mejor = DSatur(grafo)
mejor = mejorar_con_busqueda_tabu(mejor)

mientras haya tiempo:
    k_objetivo = cantidad_de_colores(mejor) - 1
    mejor_intento = ninguno

    repetir restarts_per_k veces:
        inicial = proyectar(mejor, k_objetivo)
        si es un reinicio adicional:
            diversificar(inicial)

        candidato = NSP(grafo, k_objetivo, inicial, presupuesto)
        conservar el candidato con menos conflictos

        si candidato tiene cero conflictos:
            detener los reinicios

    si ningún intento logró cero conflictos:
        detener la fase NSP

    mejor = candidato válido

intentar cantidades menores con búsqueda exacta dentro del tiempo reservado
devolver mejor
```

Para implementar la idea en otro equipo, las piezas esenciales son: una función de costo que cuente aristas monocromáticas, una inicialización válida, movimientos locales que cambien el color de vértices conflictivos, una estrategia de exploración con memoria y diversificación, y un ciclo externo que reduzca `k` solo cuando se logra una coloración sin conflictos.

## Registro en el benchmark

La configuración aparece en `build_solver_configs()` con el nombre **Mente colmena híbrida** y la etiqueta `NSP+Tabú; reinicios/k=3; exacto hasta 20s`. El benchmark ejecuta los algoritmos estocásticos varias veces, les asigna semillas y limita cada proceso con un timeout. En el bloque principal de `main.py`, el timeout de benchmark se sobrescribe a 60 segundos y se solicitan 3 ejecuciones por instancia.

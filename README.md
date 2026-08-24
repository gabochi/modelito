# modelito

Un mini modelo de lenguaje a nivel de caracteres, hecho en Python puro + NumPy, para entender cómo aprenden los LLMs jugando con las partes.

No es un transformer ni pretende serlo: es **embedding + promedio del contexto + capa de salida**, entrenado con descenso de gradiente y backprop escritos a mano. En ~90 líneas podés ver todo lo que hace.

## Cómo funciona

Para predecir el próximo carácter hace tres pasos:

```
x      = E[t]           # cada token se convierte en un vector usando la matriz de embedding E
h      = mean(x)        # promedia los vectores del contexto (acá vive "cuanto contexto mira")
logits = h @ W_out      # proyecta a un score por cada caracter posible del vocabulario
probs  = softmax(logits) # convierte scores en probabilidades
```

Las matrices `E` (`W_emb`) y `W_out` son "las famosas W": empiezan random y durante el entrenamiento se inclinan poco a poco para reducir el error.

El error se mide como *loss* (log-loss): qué tan sorprendido queda el modelo por el carácter correcto. Si baja, está aprendiendo.

## Instalación

```bash
pip install numpy matplotlib
```

## Uso rápido

```bash
python modelito.py
```

Entrena con el texto default, muestra el gráfico del error y genera texto.

## Uso interactivo

Todos los parámetros tienen valores por defecto: podés crear el modelo sin argumentos y sólo pasar lo que quieras cambiar.

```python
from modelito import Modelito

m = Modelito()                      # texto demo, dim=16, seq_len=4, lr=0.1
m.train()                           # 500 pasos por defecto

m.graficar()                        # opcional: ver cómo bajó el error

m.completar("hola", n=5)            # generar texto
m.completar("hola", temperatura=0.01)  # casi determinista
```

> Tip: `m.help()` imprime una guía completa de métodos y atributos desde la consola interactiva.

Con parámetros custom:

```python
m = Modelito(
    text="gabriel gabriel gabriel\n",  # tu training set
    dim=64,       # capacidad: probá 2 (no aprende), 64 (memoriza)
    seq_len=4,    # cuántos caracteres mira hacia atrás
    lr=0.1,       # tamaño del paso de corrección
    seed=0,       # para reproducibilidad de los pesos iniciales
)
```

Como es interactivo, podés seguir entrenando y cambiando cosas en vivo:

```python
m.lr = 0.01     # frenar antes de que oscile
m.train(300)
m.graficar()
```

## Referencia

### Constructor `Modelito(text, dim, seq_len, lr, seed)`

| Parámetro | Default | Qué es |
|-----------|---------|--------|
| `text` | `"hola mundo\n..."` | Training set: el texto del que aprende |
| `dim` | `16` | Dimensión del embedding ("cantidad de inclinaciones") |
| `seq_len` | `4` | Cuántos caracteres de contexto usa para predecir |
| `lr` | `0.1` | Learning rate: qué tan rápido corrige |
| `seed` | `0` | Semilla aleatoria de los pesos iniciales |

### Métodos

| Método | Descripción |
|--------|-------------|
| `help()` | Guía impresa de métodos, parámetros y atributos (con sus valores actuales) |
| `train(steps=500)` | Entrena `steps` pasadas de descenso de gradiente. Acumula el error en `self.losses`, así que podés llamarlo varias veces seguidas |
| `graficar()` | Opcional: grafica la curva de error acumulada hasta ahora |
| `completar(prompt, n=10, temperatura=1.0)` | Genera `n` caracteres continuando el `prompt`. `temperatura` alta = más creatividad/random; cerca de 0 = casi siempre elige lo más probable |
| `forward(tokens)` | La ecuación del modelo (útil para inspeccionar logits) |
| `softmax(x)` | Convierte scores en probabilidades |

### Atributos útiles para inspeccionar

- `m.chars`, `m.vocab_size` — vocabulario y su tamaño
- `m.stoi` / `m.itos` — diccionarios caracter↔índice
- `m.W_emb`, `m.W_out` — las matrices aprendidas
- `m.losses` — historial de error por paso

## Experimentos sugeridos

1. **Capacidad mínima**: `Modelito(dim=2)` → no puede aprender, pocas "inclinaciones" disponibles.
2. **Memorización**: `Modelito(dim=64)` → baja el error casi a cero.
3. **Tu propio texto**: pasale tu nombre repetido muchas veces y mirá si lo aprende.
4. **Temperatura**: compará `completar("hola", temperatura=2)` vs `temperatura=0.01`.
5. **Learning rate**: probá `lr=1.0` y mirá cómo el error oscila y explota; después `lr=0.001` y mirá lo lento que baja.

## Limitaciones (a propósito)

- Contexto promediado, sin atención ni posiciones.
- Nivel de carácter, no de palabra/token.
- Sin validación: mide error sobre lo mismo que entrena (se puede memorizar).

Ideal como primer escalón antes de mirar algo como nanoGPT.

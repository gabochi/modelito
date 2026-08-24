import numpy as np
import matplotlib.pyplot as plt

TEXTO_DEFAULT = "hola mundo\nhola luna\nchau mundo\n"


class Modelito:
    """Mini modelo de lenguaje: embedding + promedio + capa de salida."""

    def __init__(self, text=TEXTO_DEFAULT, dim=16, seq_len=4, lr=0.1, seed=0):
        """Crea el modelo: arma el vocabulario y inicializa los pesos."""
        # --- TRAINING SET ---
        self.text = text
        self.chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(self.chars)
        self.data = np.array([self.stoi[c] for c in text])
        self.losses = []

        # --- HIPERPARAMETROS ---
        self.dim = dim          # dimensiones = cantidad de inclinaciones. Probá 2, 8, 32
        self.seq_len = seq_len  # cuanto contexto mira
        self.lr = lr            # que tan rapido corrige la inclinacion
        self.seed = seed        # solo afecta los pesos iniciales

        # --- PESOS: las famosas W, empiezan random ---
        np.random.seed(seed)
        self.W_emb = np.random.randn(self.vocab_size, self.dim) * 0.5  # E en la formula
        self.W_out = np.random.randn(self.dim, self.vocab_size) * 0.5

    @staticmethod
    def softmax(x):
        """Convierte scores en probabilidades que suman 1."""
        e = np.exp(x - x.max())
        return e / e.sum()

    def forward(self, tokens):
        """La ecuacion del modelo. Devuelve (logits, h)."""
        # Ecuacion: x = E[t], h = mean(x), logits = h @ W_out
        x = self.W_emb[tokens]
        h = x.mean(axis=0)
        return h @ self.W_out, h

    def train(self, steps=500):
        """Entrena steps pasadas de descenso de gradiente.
        Acumula el error en self.losses: podes llamarlo varias veces."""
        for _ in range(steps):
            i = np.random.randint(0, len(self.data) - self.seq_len - 1)
            inp = self.data[i:i + self.seq_len]
            target = self.data[i + self.seq_len]

            logits, h = self.forward(inp)
            probs = self.softmax(logits)
            self.losses.append(-np.log(probs[target] + 1e-9))

            # Backprop = "cuanto me equivoque, corrijo la inclinacion"
            dlogits = probs.copy()
            dlogits[target] -= 1

            dW_out = np.outer(h, dlogits)
            dh = self.W_out @ dlogits

            for t in inp:
                self.W_emb[t] -= self.lr * dh / self.seq_len
            self.W_out -= self.lr * dW_out

    def graficar(self):
        """Opcional: grafica la curva de error acumulada hasta ahora."""
        plt.plot(self.losses)
        plt.title("Como baja el error mientras las W se inclinan")
        plt.xlabel("paso")
        plt.ylabel("error")
        plt.show()

    def completar(self, prompt, n=10, temperatura=1.0):
        """Genera n caracteres continuando el prompt.
        temperatura alta = mas random; cerca de 0 = casi determinista."""
        res = prompt
        tokens = [self.stoi[c] for c in prompt[-self.seq_len:]]
        for _ in range(n):
            logits, _ = self.forward(np.array(tokens[-self.seq_len:]))
            probs = self.softmax(logits / temperatura)
            nxt = np.random.choice(self.vocab_size, p=probs)  # T alta = mas random
            res += self.itos[nxt]
            tokens.append(nxt)
        return res

    def help(self):
        """Guia interactiva: metodos, parametros y atributos de este Modelito."""
        bar = "=" * 66
        sub = "-" * 66
        print(bar)
        print("MODELITO - mini modelo de lenguaje a nivel de caracteres")
        print(bar)
        print("Ecuacion:")
        print("  x      = E[t]             embedding de cada token")
        print("  h      = mean(x)          promedio del contexto")
        print("  logits = h @ W_out        un score por cada caracter posible")
        print("  probs  = softmax(logits)  scores -> probabilidades")
        print(sub)
        print("PARAMETROS DEL CONSTRUCTOR (default -> valor actual)")
        texto = "demo" if self.text == TEXTO_DEFAULT else "custom"
        print(f"  text     demo -> {texto:<8} training set ({len(self.text)} caracteres)")
        print(f"  dim        16 -> {self.dim:<8} dimension del embedding ('inclinaciones')")
        print(f"  seq_len     4 -> {self.seq_len:<8} cuantos caracteres mira de contexto")
        print(f"  lr        0.1 -> {self.lr:<8} tamano del paso de correccion")
        print(f"  seed        0 -> {self.seed:<8} solo afecta los pesos iniciales")
        print(sub)
        print("METODOS")
        print("  m.train(steps=500)             entrena; acumula error en m.losses,")
        print("                                 se puede llamar varias veces seguidas")
        print("  m.graficar()                   OPCIONAL: curva de error hasta ahora")
        print("  m.completar(prompt, n=10,      genera texto continuando el prompt;")
        print("             temperatura=1.0)    T alta = creativo, T ~ 0 = repetitivo")
        print("  m.forward(tokens)              la ecuacion cruda, devuelve (logits, h)")
        print("  m.softmax(x)                   scores -> probabilidades")
        print("  m.help()                       esta guia")
        print(sub)
        print("ATRIBUTOS UTILES PARA INSPECCIONAR")
        print(f"  m.chars ({self.vocab_size} simbolos), m.stoi, m.itos   el vocabulario")
        print(f"  m.W_emb  shape {str(self.W_emb.shape):<14} matriz E aprendida")
        print(f"  m.W_out  shape {str(self.W_out.shape):<14} capa de salida aprendida")
        print(f"  m.losses {len(self.losses)} pasos registrados   historial de error")
        print("  m.lr, m.seq_len, m.dim                  cambialos en vivo!")
        print(sub)
        print("EJEMPLOS RAPIDOS")
        print("  m.train(200); m.graficar()")
        print("  m.completar('hola', n=5)")
        print("  m.completar('hola', temperatura=0.01)")
        print("  m.lr = 0.01; m.train(300)      reentrenar mas fino")
        print(bar)


if __name__ == "__main__":
    m = Modelito()
    print(f"Vocabulario: {m.chars}")

    m.train(steps=500)
    m.graficar()

    print("\n--- Probando ---")
    for p in ["hola", "chau", "la m"]:
        print(f"{p} -> {m.completar(p, 5)}")

    print("\nJUGUETES PARA PROBAR:")
    print("1. m = Modelito(texto, dim=2) y ve como no puede aprender (pocas inclinaciones)")
    print("2. m = Modelito(texto, dim=64) y ve como memoriza perfecto")
    print("3. Cambia text por tu nombre repetido muchas veces")
    print("4. m.completar('hola', temperatura=0.01) para respuestas casi deterministas")

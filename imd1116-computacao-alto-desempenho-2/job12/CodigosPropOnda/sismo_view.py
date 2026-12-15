import numpy as np
import matplotlib.pyplot as plt

dados = np.loadtxt("receiver.dat")

tempo = dados[:, 0]
amplitude = dados[:, 1]

# Normalização
amplitude = amplitude / np.max(np.abs(amplitude))

fig, ax = plt.subplots(figsize=(5, 8))

# Traço
ax.plot(amplitude, tempo, linewidth=0.8)

# Preenche amplitudes positivas
ax.fill_betweenx(
    tempo,
    0,
    amplitude,
    where=(amplitude >= 0),
    alpha=0.7
)

# Linha zero
ax.axvline(0, linewidth=0.5)

# Tempo aumenta para baixo
ax.invert_yaxis()

ax.set_xlabel("Amplitude")
ax.set_ylabel("Tempo (s)")
ax.set_title("Sismograma - Receptor")

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
# plt.show()
plt.savefig("sismograma.png", dpi=300)
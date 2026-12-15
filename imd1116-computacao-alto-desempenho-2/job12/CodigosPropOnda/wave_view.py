import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Dimensões do modelo
NX = 200
NZ = 100

# Número de passos de tempo
NT = 1000

# Nome dos arquivos
PREFIXO = "wavefield"

# Intervalo entre frames
STEP = 5


# --------------------------------------------------
# Lê um wavefield
# --------------------------------------------------

def ler_wavefield(it):

    nome = f"{PREFIXO}_{it:04d}.bin"

    campo = np.fromfile(
        nome,
        dtype=np.float64
    )

    return campo.reshape((NZ, NX))


# --------------------------------------------------
# Cria figura
# --------------------------------------------------

fig, ax = plt.subplots()

campo = ler_wavefield(0)

# Escala fixa para todos os frames
vmax = np.max(np.abs(campo))

# Para evitar que a escala varie
# durante a animação
vmax = 0.05

imagem = ax.imshow(
    campo,
    cmap="seismic",
    vmin=-vmax,
    vmax=vmax,
    origin="upper",
    aspect="auto"
)

ax.set_xlabel("X")
ax.set_ylabel("Z")

titulo = ax.set_title("Tempo: 0")


# Barra de cores
cbar = fig.colorbar(imagem, ax=ax)
cbar.set_label("Amplitude")


# --------------------------------------------------
# Atualiza cada frame
# --------------------------------------------------

def atualizar(frame):

    it = frame * STEP

    campo = ler_wavefield(it)

    imagem.set_data(campo)

    titulo.set_text(
        f"Tempo: {it}"
    )

    return imagem, titulo


# --------------------------------------------------
# Cria animação
# --------------------------------------------------

numero_frames = NT // STEP

animacao = FuncAnimation(
    fig,
    atualizar,
    frames=numero_frames,
    interval=50,
    blit=True
)


# --------------------------------------------------
# Salva GIF
# --------------------------------------------------

animacao.save(
    "wavefield.gif",
    writer=PillowWriter(fps=20)
)

plt.close()

print("GIF gerado: wavefield.gif")
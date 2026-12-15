# Relatorio - Borramento paralelo de imagens com CUDA e NPP

## 1. Objetivo

Implementar o borramento de imagens em paralelo com CUDA e com a biblioteca
NVIDIA Performance Primitives (NPP), comparando as duas abordagens com o codigo
sequencial fornecido.

## 2. Algoritmo sequencial de referencia

O programa original percorre cada pixel e cada canal. Para cada componente,
soma os valores da vizinhanca quadrada de raio 25 (janela 51x51) e divide pela
quantidade de amostras validas. Nas bordas, coordenadas fora da imagem sao
ignoradas.

## 3. Implementacao CUDA

Foi criado um kernel em que cada thread calcula um pixel. A coordenada horizontal
e obtida com `blockIdx.x` e `threadIdx.x`; a vertical, com `blockIdx.y` e
`threadIdx.y`. A grid e bidimensional e cobre a imagem por blocos. O kernel
verifica os limites para que blocos parcialmente preenchidos nao escrevam fora
da imagem.

Cada thread acumula os vizinhos dos tres canais RGB e grava um pixel no buffer
de saida. A versao atual privilegia clareza e correspondencia com o algoritmo
original; nao usa memoria compartilhada.

## 4. Implementacao NPP

A implementacao utiliza `nppiFilterBox_8u_C3R`, filtro box de 8 bits e tres
canais. A imagem e carregada em RGB. Como a regra de borda do codigo original
nao e a mesma da operacao NPP com borda replicada, o NPP processa somente o
interior, onde toda a mascara 51x51 esta dentro da imagem. A borda restante e
calculada pela rotina CPU com a regra original.

A biblioteca NPP e otimizada e pode usar estrategias internas diferentes da
implementacao CUDA didatica. O resultado numerico e validado por MAE e diferenca
maxima, pois o arredondamento da media pode diferir do truncamento inteiro do
codigo original.

## 5. Metodologia de desempenho

O programa mede:
- CPU: processamento sequencial.
- CUDA kernel: somente execucao do kernel, via eventos CUDA.
- CUDA total: alocacao, H2D, kernel, sincronizacao e D2H.
- NPP filtro: somente a chamada ao filtro NPP.
- NPP total: alocacao, H2D, filtro, D2H e acabamento da borda em CPU.

O worker Slurm testa blocos 8x8, 16x16, 32x8 e 32x16 na mesma imagem. Para
conclusoes mais robustas, cada configuracao deve ser repetida e comparada pela
mediana. Tambem e recomendavel repetir com imagens de dimensoes diferentes.

### Resultados experimentais

| Dimensoes | Bloco | CPU (s) | CUDA kernel (s) | CUDA total (s) | NPP filtro (s) | NPP total (s) |
|---|---:|---:|---:|---:|---:|---:|
| preencher | 8x8 | | | | | |
| preencher | 16x16 | | | | | |
| preencher | 32x8 | | | | | |
| preencher | 32x16 | | | | | |

**Os campos devem ser preenchidos com os logs da execucao real.** Os arquivos
fornecidos nao incluem uma imagem de teste nem resultados de execucao em GPU.

## 6. Discussao da grid multidimensional

A grid 2D representa diretamente a geometria da imagem: o eixo X corresponde
a largura e o eixo Y a altura. Isso torna o calculo das coordenadas intuitivo,
permite cobrir imagens de dimensoes arbitrarias com arredondamento para cima e
distribui o trabalho entre muitos blocos.

A principal limitacao e que os pixels da borda podem gerar threads inativas nos
blocos parcialmente ocupados. Alem disso, o tamanho do bloco afeta ocupacao,
quantidade de blocos e comportamento dos acessos a memoria. Um bloco 16x16 e
um ponto de partida equilibrado, mas 32x8 ou 32x16 podem ser melhores em algumas
GPUs e formatos de imagem. Nao existe uma configuracao universalmente superior.

O kernel direto tambem relê muitos pixels em janelas vizinhas. Memoria
compartilhada com halo pode reduzir essa redundancia, mas exige sincronizacao,
mais complexidade e uma escolha cuidadosa do tile.

## 7. Conclusao

A implementacao CUDA explora paralelismo por pixel com grid bidimensional. A
implementacao NPP utiliza um filtro de alto nivel da biblioteca NVIDIA. A
comparacao deve considerar tanto o tempo isolado do kernel/filtro quanto o
tempo total com transferencias e processamento auxiliar. A conclusao sobre
qual abordagem e mais rapida deve ser baseada nos tempos medidos na GPU e nas
dimensoes de imagem utilizadas.

# Tarefa 18 — Escalonador Líder–Trabalhador

## Objetivo

Distribuir dinamicamente fontes sísmicas independentes entre processos MPI. Cada trabalhador executa a propagação CUDA da onda para a posição da fonte recebida. O mestre acompanha as conclusões e entrega novas tarefas aos trabalhadores que ficam disponíveis.

## Organização

O rank 0 atua exclusivamente como mestre. Os ranks 1 até `P-1` são trabalhadores. Portanto, o programa exige pelo menos três processos MPI: um mestre e dois trabalhadores.

Uma tarefa é representada pela estrutura `SourceTask`, que contém o identificador da fonte e suas coordenadas `(x,z)`. O mestre envia a estrutura ao trabalhador usando `MPI_Send`. O trabalhador executa uma simulação e retorna uma estrutura `SourceResult`, contendo o identificador, o rank, o tempo de cálculo e a amplitude máxima do campo final.

## Escalonamento dinâmico

1. O mestre envia uma fonte inicial a cada trabalhador disponível.
2. O mestre aguarda uma conclusão usando `MPI_Recv` com `MPI_ANY_SOURCE`.
3. Quando recebe o resultado, identifica qual trabalhador terminou.
4. Se ainda existem fontes pendentes, envia a próxima fonte para esse trabalhador.
5. Quando não existem mais tarefas, envia uma tarefa especial com `source_id = -1`, que representa STOP.
6. O experimento termina após todos os trabalhadores alcançarem a barreira MPI.

Esse mecanismo distribui mais tarefas aos trabalhadores que terminam mais cedo. Não há divisão estática do total de fontes em blocos fixos.

## Prevenção de deadlock

O protocolo evita dependências circulares de comunicação:

- O mestre permanece recebendo resultados enquanto há tarefas em execução.
- O trabalhador envia apenas uma mensagem pequena de conclusão; não envia o campo de onda completo pela rede.
- Após enviar o resultado, o trabalhador aguarda a próxima tarefa.
- O mestre envia a próxima tarefa somente ao trabalhador cuja conclusão acabou de receber.
- A mensagem STOP também é enviada ao trabalhador que está aguardando uma nova tarefa.
- A barreira é usada somente entre experimentos, depois que todos receberam STOP; ela não participa do ciclo de distribuição.

Assim, não há um cenário em que o mestre espera uma mensagem que um trabalhador não possa enviar, ou em que um trabalhador aguarda uma resposta enquanto o mestre aguarda outro trabalhador.

## Experimentos

O programa mede o tempo total para 4, 8, 16, 32 e 64 fontes sísmicas, mantendo constantes `NX`, `NZ` e `NT`. O tempo total é medido pelo mestre com `MPI_Wtime`, desde o início da distribuição até a conclusão de todos os trabalhadores.

O CSV registra também quantas fontes cada trabalhador processou e o tempo acumulado de cálculo. `plot.py` produz:

- `data/tempo_vs_fontes.png`: tempo total em função do número de fontes.
- `data/distribuicao_trabalhadores.png`: quantidade de fontes atribuída a cada trabalhador.

## Análise dos resultados

Preencha esta seção após executar o job no cluster:

- O tempo total tende a crescer com o número de fontes, pois cada fonte exige uma simulação completa.
- A distribuição dinâmica pode reduzir o desequilíbrio quando os tempos individuais variam, pois o trabalhador mais rápido recebe mais tarefas.
- Com poucas fontes, a comunicação e a inicialização CUDA representam uma parcela maior do tempo total.
- Com muitas fontes, o custo de cálculo tende a dominar, e o escalonador mantém os trabalhadores ocupados enquanto houver tarefas pendentes.
- O ganho de desempenho é limitado pelo número de GPUs disponíveis, pelo custo de inicialização de cada simulação e pelo trabalho realizado pelo mestre.

Não inclua valores de speedup ou eficiência sem calculá-los a partir dos tempos medidos.

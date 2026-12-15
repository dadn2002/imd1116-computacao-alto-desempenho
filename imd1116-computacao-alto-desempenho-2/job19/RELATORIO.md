# Tarefa 19 - Multiplicacao de matriz em memoria distribuida

## Objetivo
Calcular `y = A*x`, com A de dimensao MxN e x de tamanho N, distribuindo
as linhas de A entre processos MPI.

## Distribuicao e comunicacao
O processo 0 inicializa a matriz A e o vetor x. O vetor x completo e enviado
a todos os processos por `MPI_Bcast`. As linhas da matriz sao divididas em
blocos contiguos de mesmo tamanho e distribuidas com `MPI_Scatter`.
Cada processo calcula os produtos escalares correspondentes as suas linhas.
Por fim, `MPI_Gather` reune os segmentos locais de y no processo 0.

A implementacao usa `MPI_Scatter` e `MPI_Gather` com contagens iguais.
Assim, M deve ser divisivel pelo numero de processos. Os experimentos usam
dimensoes 512, 1024, 2048 e 4096, todas divisiveis por 2, 4 e 8.

## Medicao
O tempo paralelo inclui a distribuicao de A, a multiplicacao local e a coleta
de y. Antes de cada repeticao, os processos sincronizam com `MPI_Barrier`.
O tempo paralelo da repeticao e o maior tempo local, obtido com `MPI_Reduce`
e `MPI_MAX`. O valor apresentado e a media das repeticoes.

O processo 0 tambem calcula uma referencia sequencial. As metricas sao:
- Speedup: `S(P) = Tserial / Tparalelo(P)`.
- Eficiencia: `E(P) = S(P) / P`.

O campo `max_error` verifica a diferenca maxima entre o vetor paralelo e a
referencia sequencial.

## Avaliacao dos resultados
Preencha esta secao com os valores obtidos em `data/job19_results.csv` e
os graficos gerados por `plot.py`. Compare:
1. Como o tempo paralelo varia com M e N.
2. Como o speedup varia com o numero de processos.
3. Se a eficiencia cai quando P aumenta.
4. Em que tamanhos o custo de comunicacao passa a ser pequeno em relacao
   ao custo do calculo.

Para matrizes pequenas, o custo de `MPI_Scatter`, `MPI_Bcast`, `MPI_Gather`
e sincronizacao pode ser comparavel ou superior ao calculo, reduzindo o
speedup. Para matrizes maiores, o calculo O(MN) tende a dominar mais a
comunicacao, embora o resultado real dependa da rede, dos nos e da carga.

## Execucao em dois nos
O script Slurm solicita explicitamente dois nos e executa com 2, 4 e 8
processos, distribuindo metade dos processos em cada no. Isso atende ao
requisito de execucao em pelo menos dois nos. Confirme no log do Slurm os
nos alocados antes de entregar o relatorio.

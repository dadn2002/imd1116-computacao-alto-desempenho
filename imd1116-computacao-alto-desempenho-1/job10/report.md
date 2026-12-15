
            ESTRATÉGIAS E RECOMENDAÇÕES DE PARALELISMO

Hardware: Lenovo IdeaPad S145-15API
Processador: AMD Ryzen 5 3500U (4 Núcleos / 8 Threads, Arquitetura Zen+)
GPU: AMD Radeon Vega Graphics (Integrada)
Memória: ~9.6 GiB RAM (Compartilhada / UMA)

--------------------------------------------------------------------------------
1. RESUMO DOS NÍVEIS DE PARALELISMO SUPORTADOS
--------------------------------------------------------------------------------
- Instrução (ILP): Pipelining e Execution Engines Out-of-Order.
- Vetorização (SIMD): Extensões AVX, AVX2, FMA, SSE4.1/4.2 e SHA-NI.
- Threads (SMT): Simultaneous Multithreading (2 threads/núcleo físico).
- Multicore (Memória Compartilhada): 4 núcleos físicos de processamento.
- Heterogêneo (GPGPU): Compute Units Radeon Vega via OpenCL/Vulkan Compute/ROCm.

--------------------------------------------------------------------------------
2. ANÁLISE E ADEQUAÇÃO DAS ESTRATÉGIAS
--------------------------------------------------------------------------------
* Vetorização Explícita (SIMD / AVX2):
  - Adequação: ALTA.
  - Aplicação: Laços intensivos em dados numéricos, processamento de sinais e 
    álgebra linear. Permite até 8 operações de ponto flutuante de precisão 
    simples simultâneas por núcleo usando AVX2/FMA.

* Paralelismo de Memória Compartilhada (OpenMP / pthreads):
  - Adequação: EXCELENTE (Nível Primário).
  - Aplicação: Baixíssima latência via cache L3 compartilhado (4 MiB) em nó 
    único UMA/NUMA.

* Computação Heterogênea em GPU (OpenCL / Vulkan Compute / ROCm):
  - Adequação: MODERADA A ALTA.
  - Aplicação: Tarefas massivamente paralelas de alta complexidade SIMD/SIMT. 
    Beneficia-se de zero-copy na memória compartilhada, mas limitada pela 
    largura de banda da RAM do sistema.

* Paralelismo em Memória Distribuída (MPI):
  - Adequação: NÃO RECOMENDADA LOCALMENTE.
  - Motivo: Alto overhead de comunicação IPC/Sockets para um único sistema.

--------------------------------------------------------------------------------
3. RECOMENDAÇÕES PRÁTICAS PARA IMPLEMENTAÇÃO
--------------------------------------------------------------------------------
1. Combinação Ideal (OpenMP + AVX2):
   - Representa o ponto ótimo de desempenho na CPU. Divida o problema em 
     4 threads principais e utilize vetores de 256 bits (AVX2/FMA) dentro de 
     cada thread.

2. Ajuste Fino de Threads e Afinidade:
   - Para cargas CPU-bound pesadas: Use exatamente 4 threads para evitar 
     contenção nas unidades funcionais do núcleo físico.
   - Para cargas I/O-bound ou concorrentes: Utilize até 8 threads via SMT.
   - Configuração de afinidade (OpenMP):
     export OMP_PLACES=cores
     export OMP_PROC_BIND=close

3. Otimização do Cache L3:
   - Reorganize o acesso à memória usando técnicas de agrupamento (loop tiling/
     blocking) com blocos menores que 4 MiB para mitigar cache misses no L3.

4. Opções de Compilação (GCC/Clang):
   - Utilize as flags: -O3 -mavx2 -mfma -fopenmp
--------------------------------------------------------------------------------
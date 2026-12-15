#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define VALOR_N 500000

// Sim
double get_time_sec(void) {
    return omp_get_wtime();
}

int is_prime(int num) {
    if (num < 2) return 0;
    for (int i = 2; i * i <= num; i++) {
        if (num % i == 0) {
            return 0;
        }
    }
    return 1;
}

int count_primes_seq(int n) {
    int contador = 0;
    for (int i = 2; i <= n; i++) {
        if (is_prime(i)) {
            contador++;
        }
    }
    return contador;
}

int count_primes_par(int n) {
    int contador = 0;
    
    #pragma omp parallel for reduction(+:contador) // Better than atomic (Found it recently)
    for (int i = 2; i <= n; i++) {
        if (is_prime(i)) {
            contador++;
        }
    }
    
    return contador;
}

void reason_as_text(void) {
    printf("\n============================= POTATO =============================\n");
    printf("[1] Correção e Race Conditions:\n");
    printf("    - Contador++ é o problema e para resolver a clause:\n");
    printf("      '#pragma omp parallel for reduction(+:contador)'\n");
    printf("      VER | OpenMP API 6.0 - reduction clause [7.6.10] [5.5.8] |\n\n");

    printf("[2] Distribuição de Carga (Load Balancing):\n");
    printf("    - O teste de primalidade para números maiores exige muito mais iterações\n");
    printf("      do que para números pequenos. O loop padrão do OpenMP pode gerar\n");
    printf("      desbalanceamento de carga se as threads pegarem blocos estáticos desiguais.\n");
    printf("      (Poderia ser otimizado com 'schedule(dynamic)' se necessário).\n\n");

    printf("[3] Desempenho (Speedup):\n");
    printf("    - Para valores de 'n' grandes, o ganho de desempenho (speedup) fica evidente,\n");
    printf("      pois o custo computacional de fatoração é distribuído entre os núcleos da CPU.\n");
    printf("===================================================================\n");
}

int main(int argc, char *argv[]) {
    int n = VALOR_N;

    printf("Iniciando contagem de primos de 2 até %d...\n\n", n);

    // 1. Execução Sequencial
    double start_seq = get_time_sec();
    int primos_seq = count_primes_seq
(n);
    double end_seq = get_time_sec();
    double time_seq = end_seq - start_seq;

    // 2. Execução Paralela
    double start_par = get_time_sec();
    int primos_par = count_primes_par(n);
    double end_par = get_time_sec();
    double time_par = end_par - start_par;

    // Exibição dos Resultados
    printf("=============================================================\n");
    printf("RESULTADOS DE DESEMPENHO\n");
    printf("=============================================================\n");
    printf("Primos encontrados (Sequencial): %d\n", primos_seq);
    printf("Primos encontrados (Paralelo)  : %d\n", primos_par);
    printf("Status de Correção             : %s\n", (primos_seq == primos_par) ? "OK (Iguais)" : "ERRO");
    printf("-------------------------------------------------------------\n");
    printf("Tempo Sequencial : %.6f segundos\n", time_seq);
    printf("Tempo Paralelo   : %.6f segundos\n", time_par);
    
    if (time_par > 0) {
        printf("Speedup          : %.2fx\n", time_seq / time_par);
    }
    printf("=============================================================\n");

    reason_as_text();

    return 0;
}
/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ ./job5/potato
Iniciando contagem de primos de 2 até 500000...

=============================================================
RESULTADOS DE DESEMPENHO
=============================================================
Primos encontrados (Sequencial): 41538
Primos encontrados (Paralelo)  : 41538
Status de Correção             : OK (Iguais)
-------------------------------------------------------------
Tempo Sequencial : 0.153494 segundos
Tempo Paralelo   : 0.052355 segundos
Speedup          : 2.93x
=============================================================
*/

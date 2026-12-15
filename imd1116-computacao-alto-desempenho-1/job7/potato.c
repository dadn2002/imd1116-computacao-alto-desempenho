#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <omp.h>

int is_prime(long n) {
    if (n < 2) return 0;
    if (n == 2) return 1;
    if (n % 2 == 0) return 0;
    long limit = (long)sqrt(n); // Cool number theory question
    for (long i = 3; i <= limit; i += 2) {
        if (n % i == 0) return 0;
    }
    return 1;
}

// Medição de tempo monotônica em segundos
double get_time_sec(void) {
    return omp_get_wtime();
}

// -----------------------------------------------------------------------------
// Parte 1: Versões com Cláusulas de Variáveis
// -----------------------------------------------------------------------------

long count_primes_private(long n) {
    long count = 0;
    #pragma omp parallel for private(count)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) {
            count++;
        }
    }
    return count; // Incorreto: variavel count local de cada thread descarta resultados no final
}

long count_primes_firstprivate(long n) {
    long count = 0;
    #pragma omp parallel for firstprivate(count)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) {
            count++;
        }
    }
    return count; // Incorreto: inicializa com o valor mestre (0), mas descarta alterações ao fim
}

long count_primes_lastprivate(long n) {
    long count = 0;
    #pragma omp parallel for lastprivate(count)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) {
            count++;
        }
    }
    return count; // Incorreto: copia apenas o valor da thread que executou a última iteração (i = n)
}

long count_primes_firstlastprivate(long n) {
    long count = 0;
    #pragma omp parallel for firstprivate(count) lastprivate(count)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) {
            count++;
        }
    }
    return count; // Incorreto: combina a cópia inicial com a gravação final do último laço
}

// default(none) com redução correta
long count_primes_default_none(long n) {
    long count = 0;
    long i;
    #pragma omp parallel for default(none) shared(n) private(i) reduction(+:count)
    for (i = 2; i <= n; i++) {
        if (is_prime(i)) {
            count++;
        }
    }
    return count;
}

long count_primes_reduction(long n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) {
            count++;
        }
    }
    return count;
}

// -----------------------------------------------------------------------------
// Parte 2: Versões com Escalonadores (baseadas na melhor versão: reduction)
// -----------------------------------------------------------------------------

long count_primes_sched_static(long n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count) schedule(static)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) count++;
    }
    return count;
}

long count_primes_sched_dynamic(long n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count) schedule(dynamic, 1000)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) count++;
    }
    return count;
}

long count_primes_sched_guided(long n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count) schedule(guided, 1000)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) count++;
    }
    return count;
}

long count_primes_sched_auto(long n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count) schedule(auto)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) count++;
    }
    return count;
}

long count_primes_sched_runtime(long n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count) schedule(runtime)
    for (long i = 2; i <= n; i++) {
        if (is_prime(i)) count++;
    }
    return count;
}

// D
void reason_as_text(void) {
    printf("\n=================== EXPLICAÇÃO DOS RESULTADOS ===================\n");

    printf("[1] Comparação de Cláusulas (private, first/lastprivate, reduction):\n");
    printf("    - private / firstprivate / lastprivate / first+lastprivate:\n");
    printf("      Falham na contagem global. 'private' cria cópias sem somar ao fim;\n");
    printf("      'lastprivate' copia apenas o valor gerado na última iteração do laço.\n");
    printf("    - reduction e default:\n");
    printf("      Apresentam O MELHOR DESEMPENHO e exatidão. Cada thread calcula sua contagem\n");
    printf("      local e o OMP realiza a combinação final eficientemente sem race conditions.\n\n");

    printf("[2] Análise do Comportamento dos Escalonadores (Schedules):\n");
    printf("    - Desbalanceamento de Carga:\n");
    printf("      Testar a primalidade de números grandes exige muito mais divisões do que\n");
    printf("      para números pequenos (O(sqrt(N))).\n");
    printf("    - static:\n");
    printf("      Threads que recebem o bloco final trabalham consideravelmente mais,\n");
    printf("      gerando alto desbalanceamento de carga.\n");
    printf("    - dynamic e guided:\n");
    printf("      Oferecem O MELHOR TEMPO. Como a carga varia, 'dynamic' e 'guided'\n");
    printf("      redistribuem os blocos sob demanda, evitando ociocidade de threads.\n");

    printf("=================================================================\n");
}

int main(int argc, char *argv[]) {
    long limits[] = {5000000, 10000000, 20000000};
    size_t num_tests = sizeof(limits) / sizeof(limits[0]);
    long test_n = limits[1];

    printf("Iniciando Benchmark: Contador de Numeros Primos (OpenMP)\n");

    printf("\n=============================================================\n");
    printf("Comparacao de Clausulas de Escopo (N = %ld)\n", test_n);
    printf("=============================================================\n");
    
    double start = get_time_sec();
    long res = count_primes_private(test_n);
    printf("[private]             Tempo: %.6f s | Primos: %ld (Incorreto)\n", get_time_sec() - start, res);

    start = get_time_sec();
    res = count_primes_firstprivate(test_n);
    printf("[firstprivate]        Tempo: %.6f s | Primos: %ld (Incorreto)\n", get_time_sec() - start, res);

    start = get_time_sec();
    res = count_primes_lastprivate(test_n);
    printf("[lastprivate]         Tempo: %.6f s | Primos: %ld (Incorreto)\n", get_time_sec() - start, res);

    start = get_time_sec();
    res = count_primes_firstlastprivate(test_n);
    printf("[first+lastprivate]   Tempo: %.6f s | Primos: %ld (Incorreto)\n", get_time_sec() - start, res);

    start = get_time_sec();
    res = count_primes_default_none(test_n);
    printf("[default(none)]       Tempo: %.6f s | Primos: %ld (Correto)\n", get_time_sec() - start, res);

    start = get_time_sec();
    res = count_primes_reduction(test_n);
    printf("[reduction]           Tempo: %.6f s | Primos: %ld (Correto)\n", get_time_sec() - start, res);

    printf("\n=============================================================\n");
    printf("Benchmark de Escalonadores com Aumento de N\n");
    printf("=============================================================\n");

    for (size_t k = 0; k < num_tests; k++) {
        long n = limits[k];
        printf("\n--- Testando para N = %ld ---\n", n);

        start = get_time_sec();
        res = count_primes_sched_static(n);
        printf("Schedule STATIC  : %.6f s (Primos: %ld)\n", get_time_sec() - start, res);

        start = get_time_sec();
        res = count_primes_sched_dynamic(n);
        printf("Schedule DYNAMIC : %.6f s (Primos: %ld)\n", get_time_sec() - start, res);

        start = get_time_sec();
        res = count_primes_sched_guided(n);
        printf("Schedule GUIDED  : %.6f s (Primos: %ld)\n", get_time_sec() - start, res);

        start = get_time_sec();
        res = count_primes_sched_auto(n);
        printf("Schedule AUTO    : %.6f s (Primos: %ld)\n", get_time_sec() - start, res);

        start = get_time_sec();
        res = count_primes_sched_runtime(n);
        printf("Schedule RUNTIME : %.6f s (Primos: %ld)\n", get_time_sec() - start, res);
    }

    reason_as_text();

    return 0;
}
/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ ./job7/potato
Iniciando Benchmark: Contador de Numeros Primos (OpenMP)

=============================================================
Comparacao de Clausulas de Escopo (N = 10000000)
=============================================================
[private]             Tempo: 1.543904 s | Primos: 0 (Incorreto)
[firstprivate]        Tempo: 1.569851 s | Primos: 0 (Incorreto)
[lastprivate]         Tempo: 1.531679 s | Primos: 102340165273569 (Incorreto)
[first+lastprivate]   Tempo: 1.585043 s | Primos: 77729 (Incorreto)
[default(none)]       Tempo: 1.600526 s | Primos: 664579 (Correto)
[reduction]           Tempo: 1.519639 s | Primos: 664579 (Correto)

=============================================================
Benchmark de Escalonadores com Aumento de N
=============================================================

--- Testando para N = 5000000 ---
Schedule STATIC  : 0.615477 s (Primos: 348513)
Schedule DYNAMIC : 0.527596 s (Primos: 348513)
Schedule GUIDED  : 0.524828 s (Primos: 348513)
Schedule AUTO    : 0.596436 s (Primos: 348513)
Schedule RUNTIME : 0.526769 s (Primos: 348513)

--- Testando para N = 10000000 ---
Schedule STATIC  : 1.519199 s (Primos: 664579)
Schedule DYNAMIC : 1.411123 s (Primos: 664579)
Schedule GUIDED  : 1.452296 s (Primos: 664579)
Schedule AUTO    : 1.585269 s (Primos: 664579)
Schedule RUNTIME : 1.416026 s (Primos: 664579)

--- Testando para N = 20000000 ---
Schedule STATIC  : 3.980989 s (Primos: 1270607)
Schedule DYNAMIC : 3.856775 s (Primos: 1270607)
Schedule GUIDED  : 3.829285 s (Primos: 1270607)
Schedule AUTO    : 4.173213 s (Primos: 1270607)
Schedule RUNTIME : 3.837144 s (Primos: 1270607)
*/
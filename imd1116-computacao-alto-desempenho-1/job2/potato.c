#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// As it says
void init_array(double *v, size_t N) {
    for (size_t i = 0; i < N; i++) {
        v[i] = (double)(i % 100) * 0.5 + 1.2;
    }
}

// Sum cumulative (very big memory usage)
double sum_accumulative(const double *v, size_t N) {
    double acc = 0.0;
    for (size_t i = 0; i < N; i++) {
        acc += v[i]; // Acc incremental (not atomic indeed)
    }
    return acc;
}

// Sum with ilp
double sum_unrolled_ilp(const double *v, size_t N) {
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    double sum3 = 0.0;

    size_t i = 0;
    size_t limit = N - (N % 4);

    for (; i < limit; i += 4) {
        sum0 += v[i];
        sum1 += v[i + 1];
        sum2 += v[i + 2];
        sum3 += v[i + 3];
    }

    // The missing ones
    for (; i < N; i++) {
        sum0 += v[i];
    }

    return sum0 + sum1 + sum2 + sum3;
}

// Random timing function copied from a random repo 
// (might throw those functions in imports2.h eventually)
double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

void reason_as_text(void) {
    printf("=================== HARDCODED EXPLANATION ===================");

    printf("[*] Efeitos do Paralelismo ao Nível de Instrução (ILP):\n");
    printf("    A CPU possui múltiplas unidades funcionais (ALUs/FPUs)\n");
    printf("    e pipelines profundos para executar várias instruções por ciclo.\n\n");

    printf("[*] Soma Acumulativa Simples (Dependência de Dados):\n");
    printf("    A instrução 'acc += v[i]' é a linha do problema\n");
    printf("    Cada += acessa o valor do endereço de acc e atri\n");
    printf("    bui um novo valor, Isso impede a execução fora d\n");
    printf("    e ordem. E limita a vazão da CPU à latência da u\n");
    printf("    idade de ponto flutuante.\n\n");

    printf("[*] Quebra de Dependência via Múltiplas Variáveis:\n");
    printf("    Ao usar sum0, sum1, sum2 e sum3, criamos quatro cadeias de\n");
    printf("    dependência totalmente independentes.\n");
    printf("    O pipeline da CPU consegue manter múltiplas somas em andamento\n");
    printf("    simultaneamente, aumentando drasticamente o ILP obtido.\n\n");

    printf("[*] Atuação do Compilador em DIFERENTES NÍVEIS de Otimização:\n");
    printf("    - -O0: Praticamente transcreve diretamente em assembly o código.\n");
    printf("      Sem nenhuma otimização, o código é o mais lento possível.\n");
    printf("    - -O2: Começa a remover duplicações de códigos e reduzir operações aritmeticas\n");
    printf("      A melhora não é tão agressiva quanto o executavel final\n");
    printf("    - -O3: Vetorização, remapeamento e substituição de funções\n");
    printf("      O código gerado é praticamente obscurado, com otimizações que ignoram com-\n");
    printf("      pletamente a organização esperada de um código escrito por um ser humano.\n\n");

    printf("=============================================================");
}

int main(int argc, char *argv[]) {

    size_t sizes[] = {1000000, 10000000, 50000000, 100000000};
    size_t num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    printf("Iniciando benchmark (ILP e Otimização)");
    printf("Comparando Soma Acumulativa vs Soma ILP\n");

    for (size_t k = 0; k < num_sizes; k++) {
        size_t N = sizes[k];
        double mem_mb = (double)(N * sizeof(double)) / (1024.0 * 1024.0);

        printf("-------------------------------------------------------------");
        printf("Testando para N = %zu [Vetor: %.2f MB]", N, mem_mb);

        double *v = (double *)malloc(N * sizeof(double));

        if (!v) {
            printf("Memoryaloc Error on N = %zu!", N);
            free(v);
            continue;
        }

        // --- INICIALIZAÇÃO ---
        double start_init = get_time_sec();
        init_array(v, N);
        double end_init = get_time_sec();
        printf("Inicializacao do Vetor : %.6f segundos", end_init - start_init);

        // --- SOMA ACUMULATIVA SIMPLES ---
        double start_acc = get_time_sec();
        volatile double res_acc = sum_accumulative(v, N);
        double end_acc = get_time_sec();
        double time_acc = end_acc - start_acc;
        printf("Soma Acumulativa Simples: %.6f segundos (Resultado: %.2f)", time_acc, res_acc);

        // --- SOMA MÚLTIPLAS VARIÁVEIS ---
        double start_ilp = get_time_sec();
        volatile double res_ilp = sum_unrolled_ilp(v, N);
        double end_ilp = get_time_sec();
        double time_ilp = end_ilp - start_ilp;
        printf("Soma Paralela (x4)  : %.6f segundos (Resultado: %.2f)", time_ilp, res_ilp);

        if (time_ilp > 0) {
            double speedup = time_acc / time_ilp;
            printf("Speedup (Acumulativa / ILP): %.2fx mais rápido", speedup);
        }

        free(v);
    }
    printf("-------------------------------------------------------------");
    printf("Benchmark concluido!");

    int show_reason = 0;
    char buffer[10];

    printf("Press S/Y to see explanation!");
    if (fgets(buffer, sizeof(buffer), stdin) != NULL) {
        if (buffer[0] == 's' || buffer[0] == 'S' || buffer[0] == 'y' || buffer[0] == 'Y') {
            show_reason = 1;
        }
    }

    if (show_reason) {
        reason_as_text();
    }

    return 0;
}


/*
[i] Iniciando benchmark (ILP e Otimização)
[+] Comparando Soma Acumulativa vs Soma ILP

[i] -------------------------------------------------------------
[i] Testando para N = 1000000 [Vetor: 7.63 MB]
[+] Inicializacao do Vetor : 0.025647 segundos
[+] Soma Acumulativa Simples: 0.008023 segundos (Resultado: 25950000.00)
[+] Soma Paralela (x4)  : 0.001084 segundos (Resultado: 25950000.00)
[i] Speedup (Acumulativa / ILP): 7.40x mais rápido
[i] -------------------------------------------------------------
[i] Testando para N = 10000000 [Vetor: 76.29 MB]
[+] Inicializacao do Vetor : 0.094821 segundos
[+] Soma Acumulativa Simples: 0.031505 segundos (Resultado: 259499999.95)
[+] Soma Paralela (x4)  : 0.011472 segundos (Resultado: 259500000.01)
[i] Speedup (Acumulativa / ILP): 2.75x mais rápido
[i] -------------------------------------------------------------
[i] Testando para N = 50000000 [Vetor: 381.47 MB]
[+] Inicializacao do Vetor : 0.454964 segundos
[+] Soma Acumulativa Simples: 0.156654 segundos (Resultado: 1297500001.22)
[+] Soma Paralela (x4)  : 0.053538 segundos (Resultado: 1297499999.69)
[i] Speedup (Acumulativa / ILP): 2.93x mais rápido
[i] -------------------------------------------------------------
[i] Testando para N = 100000000 [Vetor: 762.94 MB]
[+] Inicializacao do Vetor : 0.931505 segundos
[+] Soma Acumulativa Simples: 0.348592 segundos (Resultado: 2594999999.50)
[+] Soma Paralela (x4)  : 0.132145 segundos (Resultado: 2595000000.12)
[i] Speedup (Acumulativa / ILP): 2.64x mais rápido
[i] -------------------------------------------------------------
[+] Benchmark concluido!
[i] Press S/Y to see explanation!
*/
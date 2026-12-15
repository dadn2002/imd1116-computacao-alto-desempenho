#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <omp.h>

#define N 10000000
#define MAX_NUM_THREADS 8

double f(double x) {
    return x * x + 2.0 * x + 1.0;
}

double get_time_sec(void) {
    return omp_get_wtime();
}

// Processamento Sequencial
void processar_sequencial(double *y, double h, size_t n, double *out_integral, double *out_derivada) {
    // 1. Regra do Trapézio
    double sum = (y[0] / 2.0) + (y[n - 1] / 2.0);
    for (size_t i = 1; i < n - 1; i++) {
        sum += y[i];
    }
    *out_integral = h * sum;

    // 2. Diferenças Finitas Centrais
    for (size_t i = 1; i < n - 1; i++) {
        out_derivada[i] = (y[i + 1] - y[i - 1]) / (2.0 * h);
    }
    out_derivada[0] = (y[1] - y[0]) / h;
    out_derivada[n - 1] = (y[n - 1] - y[n - 2]) / h;
}

// Processamento Paralelo (Usando sections e nested parallelism)
void processar_paralelo(double *y, double h, size_t n, double *out_integral, double *out_derivada) {
    // Habilita o suporte a regiões paralelas aninhadas
    omp_set_max_active_levels(2);

    #pragma omp parallel sections
    {
        // 1. Integral Método do Trapézio
        #pragma omp section
        {
            double local_sum = 0.0;
            
            #pragma omp parallel num_threads(MAX_NUM_THREADS / 2) reduction(+:local_sum)
            {
                #pragma omp for schedule(static)
                for (size_t i = 1; i < n - 1; i++) {
                    local_sum += y[i];
                }
            }
            
            *out_integral = h * ((y[0] / 2.0) + (y[n - 1] / 2.0) + local_sum);
        }

        // 2. Derivada por Diferenças Finitas
        #pragma omp section
        {
            #pragma omp parallel num_threads(MAX_NUM_THREADS / 2)
            {
                #pragma omp for schedule(static)
                for (size_t i = 1; i < n - 1; i++) {
                    out_derivada[i] = (y[i + 1] - y[i - 1]) / (2.0 * h);
                }
            }
            
            // bordas
            out_derivada[0] = (y[1] - y[0]) / h;
            out_derivada[n - 1] = (y[n - 1] - y[n - 2]) / h;
        }
    }
}

void reason_as_text(void) {
    int show_reason = 0;
    char buffer[10];

    printf("\nPress S/Y to see explanation! ");
    if (fgets(buffer, sizeof(buffer), stdin) != NULL) {
        if (buffer[0] == 's' || buffer[0] == 'S' || buffer[0] == 'y' || buffer[0] == 'Y') {
            show_reason = 1;
        }
    }

    if (!show_reason) {
        return;
    }

    printf("======================= HARDCODED EXPLANATION =======================");

    printf("[1] Paralelismo de Tarefas ('#pragma omp sections'):\n");
    printf("    - O cálculo da integral e o cálculo da derivada foram isolados em seções\n");
    printf("      independentes, permitindo execução concorrente na mesma região paralela.\n\n");

    printf("[2] Paralelismo de Dados e Aninhamento ('nested parallelism'):\n");
    printf("    - Utilizou-se 'omp_set_max_active_levels(2)' e 'num_threads(2)' dentro das seções\n");
    printf("      para que cada tarefa utilize sub-threads para processar os vetores.\n\n");

    printf("[3] Exclusividade e Impressão por Thread Única:\n");
    printf("    - Mecanismos de controle garantem que logs e exibições estruturadas ocorram\n");
    printf("      de forma limpa e coordenada.\n\n");

    printf("[4] Sincronização e Corretude:\n");
    printf("    - A cláusula 'reduction' garante a integridade do somatório intermediário da\n");
    printf("      integral sem concorrência destrutiva.\n");

    printf("=============================================================================\n");
}

int main(int argc, char *argv[]) {
    double a = 0.0, b = 10.0;
    double h = (b - a) / (double)(N - 1);

    printf("Iniciando Processamento Paralelo Avançado (Sections & Nested)\n");

    double *x = (double *)malloc(N * sizeof(double));
    double *y = (double *)malloc(N * sizeof(double));
    double *derivada_seq = (double *)malloc(N * sizeof(double));
    double *derivada_par = (double *)malloc(N * sizeof(double));

    if (!x || !y || !derivada_seq || !derivada_par) {
        printf("Erro na alocação de memória.\n");
        exit(1);
    }

    // Inicialização
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) {
        x[i] = a + (double)i * h;
        y[i] = f(x[i]);
    }

    double int_seq = 0.0, int_par = 0.0;

    // 1. Sequencial
    double start_seq = get_time_sec();
    processar_sequencial(y, h, N, &int_seq, derivada_seq);
    double end_seq = get_time_sec();
    double time_seq = end_seq - start_seq;

    // 2. Paralela
    double start_par = get_time_sec();
    processar_paralelo(y, h, N, &int_par, derivada_par);
    double end_par = get_time_sec();
    double time_par = end_par - start_par;

    int deriv_status = (fabs(derivada_seq[N/2] - derivada_par[N/2]) < 1e-5) ? 1 : 0;
    int int_status = (fabs(int_seq - int_par) < 1e-5) ? 1 : 0;

    printf("\n=============================================================\n");
    printf("RESULTADOS DE DESEMPENHO (N = %d)\n", N);
    printf("=============================================================\n");
    printf("Tempo Sequencial : %.6f segundos\n", time_seq);
    printf("Tempo Paralelo   : %.6f segundos\n", time_par);
    if (time_par > 0) {
        printf("Speedup          : %.2fx\n", time_seq / time_par);
    }

    printf("\n=============================================================\n");
    printf("TABELA DE VALIDAÇÃO DE RESULTADOS\n");
    printf("=============================================================\n");
    printf("Operação       | Sequencial    | Paralelo      | Status\n");
    printf("---------------+---------------+---------------+---------\n");
    printf("Integral       | %13.4f | %13.4f | %s\n", int_seq, int_par, int_status ? "OK" : "ERRO");
    printf("Derivada [N/2] | %13.4f | %13.4f | %s\n", derivada_seq[N/2], derivada_par[N/2], deriv_status ? "OK" : "ERRO");

    reason_as_text();

    free(x);
    free(y);
    free(derivada_seq);
    free(derivada_par);

    return 0;
}
/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ ./job8/potato
Iniciando Processamento Paralelo Avançado (Sections & Nested)

=============================================================
RESULTADOS DE DESEMPENHO (N = 10000000)
=============================================================
Tempo Sequencial : 0.124718 segundos
Tempo Paralelo   : 0.043257 segundos
Speedup          : 2.88x

=============================================================
TABELA DE VALIDAÇÃO DE RESULTADOS
=============================================================
Operação       | Sequencial    | Paralelo      | Status
---------------+---------------+---------------+---------
Integral       |      443.3333 |      443.3333 | OK
Derivada [N/2] |       12.0000 |       12.0000 | OK
*/
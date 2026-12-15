#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

// gcc -O3 -fopenmp -fopenmp-targets=amdgcn-amdhsa -Xopenmp-target=amdgcn-amdhsa -march=gfx902 potato.c -o potato

double get_time_sec(void) {
    return omp_get_wtime();
}

void inicializar_vetores(double *B, double *C, size_t n) {
    for (size_t i = 0; i < n; i++) {
        B[i] = (double)(i % 1000) * 0.5;
        C[i] = (double)(i % 1000) * 1.5;
    }
}

void vector_add_cpu(const double *B, const double *C, double *A, size_t n) {
    #pragma omp parallel for default(none) shared(A, B, C, n) schedule(static)
    for (size_t i = 0; i < n; i++) {
        A[i] = B[i] + C[i];
    }
}

// Execução da adição vetorial na GPU usando OpenMP Offloading
void vector_add_gpu(const double *B, const double *C, double *A, size_t n, 
                    double *t_alloc_h2d, double *t_compute, double *t_d2h) {
    
    double t0, t1, t2, t3;

    // Alocação de memória no Device e transferência de dados CPU -> GPU (B e C)
    t0 = get_time_sec();

    #pragma omp target enter data map(to: B[0:n], C[0:n]) map(alloc: A[0:n])
    t1 = get_time_sec();

    // Execução do Kernel de Computação na GPU
    #pragma omp target teams distribute parallel for default(none) shared(A, B, C, n)
    for (size_t i = 0; i < n; i++) {
        A[i] = B[i] + C[i];
    }
    t2 = get_time_sec();

    #pragma omp target exit data map(from: A[0:n]) map(release: B[0:n], C[0:n])
    t3 = get_time_sec();

    *t_alloc_h2d = t1 - t0;
    *t_compute   = t2 - t1;
    *t_d2h       = t3 - t2;
}

int validar_resultados(const double *A_cpu, const double *A_gpu, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (A_cpu[i] != A_gpu[i]) {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char *argv[]) {
    size_t tamanhos[] = {
        10000,          // 10K
        50000,          // 50K
        100000,         // 100K
        500000,         // 500K
        1000000,        // 1M
        5000000,        // 5M
        10000000,       // 10M
        50000000,       // 50M
        100000000       // 100M
    };
    int num_testes = sizeof(tamanhos) / sizeof(tamanhos[0]);

    printf("================================================================================\n");
    printf("   BENCHMARK DE ADICAO VETORIAL: OPENMP CPU VS OPENMP GPU OFFLOADING            \n");
    printf("================================================================================\n\n");

    printf("%-12s | %-12s | %-12s | %-12s | %-12s | %-8s\n",
           "Tamanho (N)", "Tempo CPU(s)", "GPU Compute", "GPU H2D (s)", "GPU Total(s)", "Status");
    printf("--------------------------------------------------------------------------------\n");

    for (int t = 0; t < num_testes; t++) {
        size_t n = tamanhos[t];

        double *A_cpu = (double *)malloc(n * sizeof(double));
        double *A_gpu = (double *)malloc(n * sizeof(double));
        double *B     = (double *)malloc(n * sizeof(double));
        double *C     = (double *)malloc(n * sizeof(double));

        if (!A_cpu || !A_gpu || !B || !C) {
            printf("Erro ao alocar memoria na CPU para N = %zu\n", n);
            exit(1);
        }

        inicializar_vetores(B, C, n);

        // Benchmark CPU
        double start_cpu = get_time_sec();
        vector_add_cpu(B, C, A_cpu, n);
        double end_cpu = get_time_sec();
        double time_cpu = end_cpu - start_cpu;

        // Benchmark GPU
        double t_h2d = 0.0, t_gpu_comp = 0.0, t_d2h = 0.0;
        vector_add_gpu(B, C, A_gpu, n, &t_h2d, &t_gpu_comp, &t_d2h);
        double time_gpu_total = t_h2d + t_gpu_comp + t_d2h;

        int ok = validar_resultados(A_cpu, A_gpu, n);

        printf("%-12zu | %-12.6f | %-12.6f | %-12.6f | %-12.6f | %-8s\n",
               n, time_cpu, t_gpu_comp, t_h2d + t_d2h, time_gpu_total, ok ? "OK" : "ERRO");

        free(A_cpu);
        free(A_gpu);
        free(B);
        free(C);
    }

    printf("================================================================================\n");

    return 0;
}
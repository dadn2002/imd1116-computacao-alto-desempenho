
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void mxv_row_major(const double *A, const double *x, double *y, size_t N) {
    // funny row x col multiplication
    for (size_t i = 0; i < N; i++) {
        double sum = 0.0;
        size_t row_offset = i * N;
        for (size_t j = 0; j < N; j++) {
            sum += A[row_offset + j] * x[j];
        }
        y[i] = sum;
    }
}

void mxv_col_major(const double *A, const double *x, double *y, size_t N) {
    // funny col x row multiplication
    for (size_t i = 0; i < N; i++) {
        y[i] = 0.0;
    }

    for (size_t j = 0; j < N; j++) {
        double xj = x[j];
        for (size_t i = 0; i < N; i++) {
            y[i] += A[i * N + j] * xj;
        }
    }
}

double get_time_sec(void) {
    // funny and precise time counter
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

void reason_as_text(void) {
    // funny explanation
    printf("=================== HARDCODED EXPLANATION ===================");
    
    printf("[*] Versao por LINHAS:\n");
    printf("    O acesso de memoria é por M[m][n] -> M[m][n+1], \n");
    printf("    Matematicamente é a soma de todos os y onde \n");
    printf("    y[i] = SUM_j A[i][j] * x[j]\n\n");
    printf("    Variáveis do tipo lista alocam, normalmente, memória\n");
    printf("    em uma sequência de endereços, na qual os do index n\n");
    printf("    ficam uma após a outra e, portanto, estão na mesma r\n");
    printf("    egiao de memória.\n\n");

    printf("[*] Versao por COLUNAS:\n");
    printf("    O acesso de memória é por M[m][n] -> M[m+1][n]\n");
    printf("    Matematicamente é um pouco mais chato de ser descrito\n");
    printf("    Mas o comportamento é feito acessando regiões diferen\n");
    printf("    tes, ao invés de endereços sequênciados, sendo necess\n");
    printf("    ário várias funções para esta movimentação\n\n");

    printf("    Outro ponto que influencia as matrizes de grande tama\n");
    printf("    nho é a alocação de memória, por questão das operaçõe\n");
    printf("    s utilizadas, a região física dos valores as quais po\n");
    printf("    dem ultrapassar os tamanhos padrões da CPU para manip\n");
    printf("    ulação de memória e etc (Naturalmente não deu tempo d\n");
    printf("    e fazer uma análise em assembly deste caso)\n\n");

    printf("=============================================================");
}

int main(int argc, char *argv[]) {

    //clear_screen();

    size_t sizes[] = {250, 500, 1000, 2000, 4000, 8000}; // 16000 uses 2GB, my computer crashed 
    size_t num_sizes = sizeof(sizes) / sizeof(sizes[0]); // Was doing other things at the same time...

    printf("Iniciando benchmark (MxV)");
    printf("Comparando Linhas vs Colunas\n");

    for (size_t k = 0; k < num_sizes; k++) {
        size_t N = sizes[k];
        double mem_mb = (double)(N * N * sizeof(double)) / (1024.0 * 1024.0); // Briefly memory evaluation

        printf("-------------------------------------------------------------");
        printf("Testando para N = %zu (%zu x %zu) [Matriz: %.2f MB]", N, N, N, mem_mb);

        // Aloc memory
        double *A     = (double *)malloc(N * N * sizeof(double));
        double *x     = (double *)malloc(N * sizeof(double));
        double *y_row = (double *)malloc(N * sizeof(double));
        double *y_col = (double *)malloc(N * sizeof(double));

        if (!A || !x || !y_row || !y_col) {
            printf("Memoryaloc Error on N = %zu!", N);
            free(A); free(x); free(y_row); free(y_col);
            continue;
        }

        // DUMPing data
        for (size_t i = 0; i < N * N; i++) A[i] = (double)(i % 100) / 10.0;
        for (size_t i = 0; i < N; i++)     x[i] = (double)(i % 50) / 5.0;

        // --- LINES ---
        double start = get_time_sec();
        mxv_row_major(A, x, y_row, N);
        double end = get_time_sec();
        double time_row = end - start;
        printf("Versao por LINHAS : %.6f segundos", time_row);

        // --- COLUMNS  ---
        start = get_time_sec();
        mxv_col_major(A, x, y_col, N);
        end = get_time_sec();
        double time_col = end - start;
        printf("Versao por COLUNAS: %.6f segundos", time_col);

        if (time_row > 0) {
            double ratio = time_col / time_row;
            printf("Razao (Colunas / Linhas): %.2fx mais lento", ratio);
        }

        // Funny memory cleanup
        free(A);
        free(x);
        free(y_row);
        free(y_col);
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
[i] Iniciando benchmark (MxV)
[+] Comparando Linhas vs Colunas

[i] -------------------------------------------------------------
[i] Testando para N = 250 (250 x 250) [Matriz: 0.48 MB]
[+] Versao por LINHAS : 0.000636 segundos
[+] Versao por COLUNAS: 0.000536 segundos
[i] Razao (Colunas / Linhas): 0.84x mais lento
[i] -------------------------------------------------------------
[i] Testando para N = 500 (500 x 500) [Matriz: 1.91 MB]
[+] Versao por LINHAS : 0.000833 segundos
[+] Versao por COLUNAS: 0.000906 segundos
[i] Razao (Colunas / Linhas): 1.09x mais lento
[i] -------------------------------------------------------------
[i] Testando para N = 1000 (1000 x 1000) [Matriz: 7.63 MB]
[+] Versao por LINHAS : 0.003118 segundos
[+] Versao por COLUNAS: 0.004365 segundos
[i] Razao (Colunas / Linhas): 1.40x mais lento
[i] -------------------------------------------------------------
[i] Testando para N = 2000 (2000 x 2000) [Matriz: 30.52 MB]
[+] Versao por LINHAS : 0.012554 segundos
[+] Versao por COLUNAS: 0.026969 segundos
[i] Razao (Colunas / Linhas): 2.15x mais lento
[i] -------------------------------------------------------------
[i] Testando para N = 4000 (4000 x 4000) [Matriz: 122.07 MB]
[+] Versao por LINHAS : 0.050129 segundos
[+] Versao por COLUNAS: 0.118876 segundos
[i] Razao (Colunas / Linhas): 2.37x mais lento
[i] -------------------------------------------------------------
[i] Testando para N = 8000 (8000 x 8000) [Matriz: 488.28 MB]
[+] Versao por LINHAS : 0.201088 segundos
[+] Versao por COLUNAS: 2.020266 segundos
[i] Razao (Colunas / Linhas): 10.05x mais lento
[i] -------------------------------------------------------------
[+] Benchmark concluido!
[i] Press S/Y to see explanation!
*/

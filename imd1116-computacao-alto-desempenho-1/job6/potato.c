#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <omp.h>

// Função f(x) a ser integrada
double f(double x) {
    return x * x + 2.0 * x + 1.0;
}

// Função para medir o tempo com precisão
double get_time_sec(void) {
    return omp_get_wtime();
}

// 1. Base
double trapezoidal_seq(double a, double b, size_t n) {
    double h = (b - a) / (double)n;
    double sum = (f(a) / 2.0) + (f(b) / 2.0);

    for (size_t i = 1; i < n; i++) {
        double x_i = a + (double)i * h;
        sum += f(x_i);
    }

    return h * sum;
}

// 2. Parallel
double trapezoidal_par_unprotected(double a, double b, size_t n) {
    double h = (b - a) / (double)n;
    double sum = (f(a) / 2.0) + (f(b) / 2.0);

    #pragma omp parallel for
    for (size_t i = 1; i < n; i++) {
        double x_i = a + (double)i * h;
        sum += f(x_i);
    }

    return h * sum;
}

// 3. Critical
double trapezoidal_par_critical(double a, double b, size_t n) {
    double h = (b - a) / (double)n;
    double sum = (f(a) / 2.0) + (f(b) / 2.0);

    #pragma omp parallel for
    for (size_t i = 1; i < n; i++) {
        double x_i = a + (double)i * h;
        #pragma omp critical
        {
            sum += f(x_i);
        }
    }

    return h * sum;
}

// 4. Atomic
double trapezoidal_par_atomic(double a, double b, size_t n) {
    double h = (b - a) / (double)n;
    double sum = (f(a) / 2.0) + (f(b) / 2.0);

    #pragma omp parallel for
    for (size_t i = 1; i < n; i++) {
        double x_i = a + (double)i * h;
        #pragma omp atomic
        sum += f(x_i);
    }

    return h * sum;
}

// 5. Reduction
double trapezoidal_par_reduction(double a, double b, size_t n) {
    double h = (b - a) / (double)n;
    double endpoints = (f(a) / 2.0) + (f(b) / 2.0);
    double internal_sum = 0.0;

    #pragma omp parallel for reduction(+:internal_sum)
    for (size_t i = 1; i < n; i++) {
        double x_i = a + (double)i * h;
        internal_sum += f(x_i);
    }

    return h * (endpoints + internal_sum);
}

// A
void reason_as_text(void) {
    int show_reason = 0;
    char buffer[10];

    printf("\nPress S/Y to see explanation and discussion! ");
    if (fgets(buffer, sizeof(buffer), stdin) != NULL) {
        if (buffer[0] == 's' || buffer[0] == 'S' || buffer[0] == 'y' || buffer[0] == 'Y') {
            show_reason = 1;
        }
    }

    if (!show_reason) {
        return;
    }

    printf("\n======================= DISCUSSÃO E ANÁLISE (TAREFA 6) =======================\n");
    printf("[1] Corretude dos Resultados:\n");
    printf("    - As versões Sequencial, com 'critical', com 'atomic' e com 'reduction'\n");
    printf("      produzem o valor matemático correto da integral.\n");
    printf("    - A versão sem tratamento ('unprotected') falha severamente na corretude devido\n");
    printf("      às condições de corrida (race conditions) simultâneas no acumulador.\n\n");

    printf("[2] Impacto da Ausência de Sincronização:\n");
    printf("    - Sem sincronização, múltiplos núcleos sobrescrevem a variável 'sum' ao mesmo\n");
    printf("      tempo, resultando em valores finais totalmente errados e imprevisíveis.\n\n");

    printf("[3] Desempenho: critical vs atomic vs reduction:\n");
    printf("    - 'critical': Extremamente lento, pois serializa o acesso ao somatório a cada iteração.\n");
    printf("    - 'atomic': Um pouco melhor que o 'critical' (instrução de hardware), mas ainda\n");
    printf("      gera enorme contenção de barramento de memória em loops massivos.\n");
    printf("    - 'reduction': A melhor opção de longe. Cada thread acumula valores em uma\n");
    printf("      variável local privada e faz uma única operação combinada ao final.\n\n");

    printf("[4] Influência do Aumento de Subdivisões (n):\n");
    printf("    - Com valores baixos de n, o overhead de criação de threads pode fazer a versão\n");
    printf("      paralela perder para a sequencial.\n");
    printf("    - Conforme n cresce (ex: 100.000.000), o custo computacional domina e o\n");
    printf("      ganho de desempenho (speedup) com 'reduction' torna-se expressivo.\n");
    printf("===============================================================================\n");
}

int main(int argc, char *argv[]) {
    double a = 0.0;
    double b = 100.0;
    size_t subdivisions[] = {1000000, 10000000, 50000000};
    size_t num_tests = sizeof(subdivisions) / sizeof(subdivisions[0]);

    printf("Iniciando Benchmark do Método do Trapézio (Intervalo [%.1f, %.1f])\n\n", a, b);

    for (size_t k = 0; k < num_tests; k++) {
        size_t n = subdivisions[k];
        printf("-------------------------------------------------------------\n");
        printf("Testando N = %zu subdivisões\n", n);
        printf("-------------------------------------------------------------\n");

        // 1. Sequencial
        double t1 = get_time_sec();
        double res_seq = trapezoidal_seq(a, b, n);
        double t2 = get_time_sec();
        printf("Sequencial        : %.6f s (Res: %.2f)\n", t2 - t1, res_seq);

        // 2. Parallel
        t1 = get_time_sec();
        double res_unp = trapezoidal_par_unprotected(a, b, n);
        t2 = get_time_sec();
        printf("Paralela (Sem Trat): %.6f s (Res: %.2f) [ERRO DE CORRETUDE]\n", t2 - t1, res_unp);

        // 3. Critical
        t1 = get_time_sec();
        double res_crit = trapezoidal_par_critical(a, b, n);
        t2 = get_time_sec();
        printf("Paralela (Critical): %.6f s (Res: %.2f)\n", t2 - t1, res_crit);

        // 4. Atomic
        t1 = get_time_sec();
        double res_atom = trapezoidal_par_atomic(a, b, n);
        t2 = get_time_sec();
        printf("Paralela (Atomic)  : %.6f s (Res: %.2f)\n", t2 - t1, res_atom);

        // 5. Reduction
        t1 = get_time_sec();
        double res_red = trapezoidal_par_reduction(a, b, n);
        t2 = get_time_sec();
        printf("Paralela (Reduction): %.6f s (Res: %.2f)\n", t2 - t1, res_red);
    }

    reason_as_text();

    return 0;
}
/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ ./job6/potato
Iniciando Benchmark do Método do Trapézio (Intervalo [0.0, 100.0])

-------------------------------------------------------------
Testando N = 1000000 subdivisões
-------------------------------------------------------------
Sequencial        : 0.009567 s (Res: 343433.33)
Paralela (Sem Trat): 0.014048 s (Res: 41824.29) [ERRO DE CORRETUDE]
Paralela (Critical): 0.129618 s (Res: 343433.33)
Paralela (Atomic)  : 0.070788 s (Res: 343433.33)
Paralela (Reduction): 0.001853 s (Res: 343433.33)
-------------------------------------------------------------
Testando N = 10000000 subdivisões
-------------------------------------------------------------
Sequencial        : 0.041402 s (Res: 343433.33)
Paralela (Sem Trat): 0.083330 s (Res: 60304.15) [ERRO DE CORRETUDE]
Paralela (Critical): 1.142626 s (Res: 343433.33)
Paralela (Atomic)  : 0.608919 s (Res: 343433.33)
Paralela (Reduction): 0.015385 s (Res: 343433.33)
-------------------------------------------------------------
Testando N = 50000000 subdivisões
-------------------------------------------------------------
Sequencial        : 0.188932 s (Res: 343433.33)
Paralela (Sem Trat): 0.407301 s (Res: 47195.20) [ERRO DE CORRETUDE]
Paralela (Critical): 7.518154 s (Res: 343433.33)
Paralela (Atomic)  : 3.347519 s (Res: 343433.33)
Paralela (Reduction): 0.054710 s (Res: 343433.33)

Press S/Y to see explanation and discussion! 
*/
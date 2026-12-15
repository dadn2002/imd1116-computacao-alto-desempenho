#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

//#include "imports.h"

// Função f(x)
double f(double x) {
    return x * x + 2.0 * x + 1.0;
}

// Trapezio
double trapezoidal_rule_seq(double a, double b, size_t n) {
    double h = (b - a) / (double)n;
    
    double sum = (f(a) / 2.0) + (f(b) / 2.0);

    for (size_t i = 1; i < n; i++) {
        double x_i = a + (double)i * h;
        sum += f(x_i);
    }

    return h * sum;
}

// Random timing function copied from a random repo 
double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

void reason_as_text(void) {
    printf("=================== HARDCODED EXPLANATION ===================");

    printf("[*] O que pode ser paralelizado:\n");
    printf("    1. O somatório intermediário (i = 1 até n - 1):\n");
    printf("       A avaliação de f(x_i) em cada subdivisão é completamente\n");
    printf("       independente das outras. Podemos ter problemas aqui ao calcular\n");
    printf("       numericamente muitas partes, mas é um limite do método numérico\n\n");

    printf("[*] Desafios e Cuidados na Paralelização:\n");
    printf("    1. Race condition:\n");
    printf("       sum += f(x_i) em paralelo pode causar vários problemas...\n\n");

    printf("    2. Sincronização:\n");
    printf("       Utilizar Mutex/Atomic operations atrasa o processo como um todo\n");
    printf("       Uma solução poderia separar em blocos e fazer somatório divinddo\n");
    printf("        o intervalo entre grandes blocos\n\n");

    printf("    3. Balanceamento de Carga:\n");
    printf("       Complexidade das operações são as mesmas para qualquer valor de X...\n");
    printf("       então uma divisão de work por threads simples seria o suficiente.\n\n");

    printf("=============================================================");
}

int main(int argc, char *argv[]) {

    //clear_screen();

    // Parametros gerais
    double a = 0.0;
    double b = 100.0;
    size_t subdivisions[] = {1000000, 10000000, 100000000, 1000000000};
    size_t num_tests = sizeof(subdivisions) / sizeof(subdivisions[0]);

    printf("Iniciando benchmark da Integral Definida (Regra do Trapézio)");
    printf("Intervalo de integração: [%.2f, %.2f]\n", a, b);

    for (size_t k = 0; k < num_tests; k++) {
        size_t n = subdivisions[k];

        printf("-------------------------------------------------------------");
        printf("Testando N = %zu subdivisões", n);

        double start = get_time_sec();
        volatile double result = trapezoidal_rule_seq(a, b, n);
        double end = get_time_sec();
        double elapsed = end - start;

        printf("Tempo de Execução : %.6f segundos (Resultado: %.6f)", elapsed, result);
    }

    printf("-------------------------------------------------------------");
    printf("Finished!");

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
[i] Iniciando benchmark da Integral Definida (Regra do Trapézio)
[+] Intervalo de integração: [0.00, 100.00]

[i] -------------------------------------------------------------
[i] Testando N = 1000000 subdivisões
[+] Tempo de Execução : 0.009317 segundos (Resultado: 343433.333334)
[i] -------------------------------------------------------------
[i] Testando N = 10000000 subdivisões
[+] Tempo de Execução : 0.047352 segundos (Resultado: 343433.333333)
[i] -------------------------------------------------------------
[i] Testando N = 100000000 subdivisões
[+] Tempo de Execução : 0.343672 segundos (Resultado: 343433.333333)
[i] -------------------------------------------------------------
[i] Testando N = 1000000000 subdivisões
[+] Tempo de Execução : 3.648147 segundos (Resultado: 343433.333333)
[i] -------------------------------------------------------------
[+] Finished oncluido!
[i] Press S/Y to see explanation!
*/
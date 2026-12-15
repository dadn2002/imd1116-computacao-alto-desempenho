#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

// Numero pontos da malha
#define NX 10000     // eixo x
#define NZ 5000     // eixo y
#define NT 1000     // eixo t

// Espacamento entre pontos
#define DX 10.0     // eixo x
#define DZ 10.0     // eixo y
#define DT 0.001    // eixo t

// Velocidade propagacao onda
#define VELOCIDADE 2000.0

// Posicao origem
#define SX 100
#define SZ 50

// Posicao detector
#define RX 150
#define RZ 50

// sin(x)=x
#define PI 3.14159265358979323846

double get_time_sec(void) {
    return omp_get_wtime();
}

// Wavelet Ricker
double ricker(double t, double f0) {
    double t0 = 1.0 / f0;
    double x = PI * f0 * (t - t0);
    return (1.0 - 2.0 * x * x) * exp(-x * x);
}

// Inicializa modelo de velocidade
void inicializa_modelo(double *vel) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int iz = 0; iz < NZ; iz++) {
        for (int ix = 0; ix < NX; ix++) {
            vel[iz * NX + ix] = VELOCIDADE;
        }
    }
}

// Salva campo de onda em binario
void salva_binario(const char *nome, double *campo) {
    FILE *fp = fopen(nome, "wb");
    if (fp == NULL) {
        perror("Erro ao abrir arquivo");
        exit(EXIT_FAILURE);
    }
    fwrite(campo, sizeof(double), NX * NZ, fp);
    fclose(fp);
}

double run_simulation(int num_threads, int salvar_arquivos) {
    double *vel     = malloc(NX * NZ * sizeof(double)); // Campo onda speed
    double *u       = calloc(NX * NZ, sizeof(double));  // Campo onda present
    double *u_old   = calloc(NX * NZ, sizeof(double));  // Campo onda past
    double *u_new   = calloc(NX * NZ, sizeof(double));  // Campo onda future

    if (!vel || !u || !u_old || !u_new) {
        printf("Erro de alocacao de memoria\n");
        exit(1);
    }

    inicializa_modelo(vel);

    FILE *receiver = NULL;
    if (salvar_arquivos) {
        receiver = fopen("receiver.dat", "w");
        if (receiver == NULL) {
            printf("Erro ao abrir receiver.dat\n");
            exit(1);
        }
    }

    double f0 = 20.0;
    double dt2 = DT * DT;

    // Easyfix
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }

    double start_time = get_time_sec();

    for (int it = 0; it < NT; it++) {
        double t = it * DT;

        // Paralelização do kernel de diferenças finitas 2D
        #pragma omp parallel for collapse(2) schedule(static)
        for (int iz = 1; iz < NZ - 1; iz++) {
            for (int ix = 1; ix < NX - 1; ix++) {
                int id = iz * NX + ix;
                double d2udx2 = (u[id + 1] - 2.0 * u[id] + u[id - 1]) / (DX * DX);
                double d2udz2 = (u[id + NX] - 2.0 * u[id] + u[id - NX]) / (DZ * DZ);

                u_new[id] = 2.0 * u[id] - u_old[id] + vel[id] * vel[id] * dt2 * (d2udx2 + d2udz2);
            }
        }

        int source_id = SZ * NX + SX;
        u_new[source_id] += ricker(t, f0);

        if (salvar_arquivos && receiver) {
            int receiver_id = RZ * NX + RX;
            fprintf(receiver, "%lf %lf\n", t, u_new[receiver_id]);

            char nome[100];
            sprintf(nome, "wavefield_%04d.bin", it);
            salva_binario(nome, u_new);
        }

        double *tmp = u_old;
        u_old = u;
        u = u_new;
        u_new = tmp;
    }

    double end_time = get_time_sec();

    if (receiver) fclose(receiver);
    free(vel);
    free(u);
    free(u_old);
    free(u_new);

    return end_time - start_time;
}

void hardcoded_explanation(void) {

}

int main() {
    printf("[i] Malha: %d x %d | Passos: %d", NX, NZ, NT);

    // 1. Execucao Sequencial (1 thread ou sem omp)
    double time_seq = run_simulation(1, 0);

    printf("\n=============================================================\n");
    printf("RESULTADOS DE DESEMPENHO\n");
    printf("=============================================================\n");
    printf("Tempo Sequencial : %.6f segundos\n", time_seq);
    printf("Threads | Tempo Paralelo (s) | Speedup | Eficiencia\n");
    printf("--------+--------------------+---------+-----------\n");

    // 2. Execucao Paralela variando de 1 a 32 threads
    for (int nt = 1; nt <= 32; nt *= 2) {
        double time_par = run_simulation(nt, 0);
        double speedup = (time_par > 0) ? (time_seq / time_par) : 0.0;
        double eficiencia = speedup / nt;

        printf("   %2d   |     %10.6f     |  %5.2fx  |   %5.2f   \n", 
               nt, time_par, speedup, eficiencia);
    }

    hardcoded_explanation();
    // printf("\nFinished execution of child job12\n");

    return 0;
}
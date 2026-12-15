#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

// Numero pontos da malha
#define NX 3000     // eixo x
#define NZ 2000     // eixo y
#define NT 4000     // eixo t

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

// -----------------------------------------------------------------
// VERSÃO 1: NÃO OTIMIZADA (Com offloading e mapeamento a cada iteração)
// -----------------------------------------------------------------
double run_simulation_gpu_nao_otimizada(int salvar_arquivos) {
    double *vel     = malloc(NX * NZ * sizeof(double));
    double *u       = calloc(NX * NZ, sizeof(double));
    double *u_old   = calloc(NX * NZ, sizeof(double));
    double *u_new   = calloc(NX * NZ, sizeof(double));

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
    long total_points = (long)NX * NZ;

    double start_time = get_time_sec();

    for (int it = 0; it < NT; it++) {
        double t = it * DT;

        // Decisão de Offloading baseada no tamanho do problema
        int use_gpu = (total_points > 5000) ? 1 : 0;

        #pragma omp target teams distribute parallel for collapse(2) if(use_gpu) map(to: vel[0:total_points], u[0:total_points], u_old[0:total_points]) map(from: u_new[0:total_points])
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

// -----------------------------------------------------------------
// VERSÃO 2: OTIMIZADA (Utilizando target data para reter dados na GPU)
// -----------------------------------------------------------------
double run_simulation_gpu_otimizada(int salvar_arquivos) {
    double *vel     = malloc(NX * NZ * sizeof(double));
    double *u       = calloc(NX * NZ, sizeof(double));
    double *u_old   = calloc(NX * NZ, sizeof(double));
    double *u_new   = calloc(NX * NZ, sizeof(double));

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
    long total_points = (long)NX * NZ;
    int use_gpu = (total_points > 5000) ? 1 : 0;

    double start_time = get_time_sec();

    // Bloco target data mantendo os arrays alocados na memória da GPU durante todo o loop temporal
    #pragma omp target data if(use_gpu) map(to: vel[0:total_points]) map(alloc: u[0:total_points], u_old[0:total_points], u_new[0:total_points])
    {
        for (int it = 0; it < NT; it++) {
            double t = it * DT;

            #pragma omp target teams distribute parallel for collapse(2) if(use_gpu)
            for (int iz = 1; iz < NZ - 1; iz++) {
                for (int ix = 1; ix < NX - 1; ix++) {
                    int id = iz * NX + ix;
                    double d2udx2 = (u[id + 1] - 2.0 * u[id] + u[id - 1]) / (DX * DX);
                    double d2udz2 = (u[id + NX] - 2.0 * u[id] + u[id - NX]) / (DZ * DZ);

                    u_new[id] = 2.0 * u[id] - u_old[id] + vel[id] * vel[id] * dt2 * (d2udx2 + d2udz2);
                }
            }

            int source_id = SZ * NX + SX;
            
            // Injeção da fonte na CPU ou atualização direta via target update se necessário
            // Para simplificar o fluxo de controle neste exemplo estruturado:
            #pragma omp target update from(u_new[source_id]) if(use_gpu)
            u_new[source_id] += ricker(t, f0);
            #pragma omp target update to(u_new[source_id]) if(use_gpu)

            if (salvar_arquivos && receiver) {
                #pragma omp target update from(u_new[0:total_points]) if(use_gpu)
                int receiver_id = RZ * NX + RX;
                fprintf(receiver, "%lf %lf\n", t, u_new[receiver_id]);

                char nome[100];
                sprintf(nome, "wavefield_%04d.bin", it);
                salva_binario(nome, u_new);
            }

            // Ponteiros de troca locais (na prática em GPU avançada costuma-se alternar ponteiros, 
            // aqui simulamos a cópia/atualização dos ponteiros lógicos no host/device)
            double *tmp = u_old;
            u_old = u;
            u = u_new;
            u_new = tmp;
            
            #pragma omp target update to(u[0:total_points], u_old[0:total_points]) if(use_gpu)
        }
    }

    double end_time = get_time_sec();

    if (receiver) fclose(receiver);
    free(vel);
    free(u);
    free(u_old);
    free(u_new);

    return end_time - start_time;
}

int main() {
    printf("[i] Malha: %d x %d | Passos: %d\n", NX, NZ, NT);
    printf("=============================================================\n");
    printf("RESULTADOS DE DESEMPENHO (OPENMP OFFLOADING - GPU)\n");
    printf("=============================================================\n");

    double time_nao_otimizada = run_simulation_gpu_nao_otimizada(0);
    double time_otimizada = run_simulation_gpu_otimizada(0);

    printf("Versao Nao Otimizada (Map por iteracao) : %.6f segundos\n", time_nao_otimizada);
    printf("Versao Otimizada    (Target Data)       : %.6f segundos\n", time_otimizada);
    
    if (time_otimizada > 0) {
        printf("Speedup da Otimizacao (Target Data)     : %.2fx\n", time_nao_otimizada / time_otimizada);
    }

    printf("\nFinished execution of job13\n");

    return 0;
}

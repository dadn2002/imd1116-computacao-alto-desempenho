#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

// Tamanho padrao da malha
#define NX 2000     // eixo x
#define NZ 1000     // eixo y
#define NT 5000     // eixo t

// Espacamento entre pontos
#define DX 10.0     // eixo x
#define DZ 10.0     // eixo y
#define DT 0.001    // eixo t

// Velocidade de propagacao da onda
#define VELOCIDADE 2000.0

// Posicao da fonte
#define SX 100
#define SZ 50

// Posicao do receptor
#define RX 150
#define RZ 50

#define PI 3.14159265358979323846

// Funcao auxiliar de tratamento de erros CUDA
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error em %s:%d - %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Wavelet Ricker
__host__ __device__ double ricker(double t, double f0) {
    double t0   = 1.0 / f0;
    double x    = PI * f0 * (t - t0);
    return (1.0 - 2.0 * x * x) * exp(-x * x);
}

double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Kernel CUDA para atualizacao do campo de onda (Diferencas Finitas 2D)
__global__ void wave_kernel(const double *vel, const double *u, const double *u_old, double *u_new, int nx, int nz, double dx, double dz, double dt) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= 1 && ix < nx - 1 && iz >= 1 && iz < nz - 1) {
        int id      = iz * nx + ix;
        double dt2  = dt * dt;

        double d2udx2 = (u[id + 1]  - 2.0 * u[id] + u[id - 1])  / (dx * dx);
        double d2udz2 = (u[id + nx] - 2.0 * u[id] + u[id - nx]) / (dz * dz);

        u_new[id] = 2.0 * u[id] - u_old[id] + vel[id] * vel[id] * dt2 * (d2udx2 + d2udz2);
    }
}

// Kernel para injetar a fonte Ricker diretamente na GPU
__global__ void inject_source_kernel(double *u_new, int source_id, double t, double f0) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        u_new[source_id] += ricker(t, f0);
    }
}

// Inicializa o modelo de velocidade
void inicializa_modelo(double *vel, int nx, int nz) {
    for (int iz = 0; iz < nz; iz++) {
        for (int ix = 0; ix < nx; ix++) {
            vel[iz * nx + ix] = VELOCIDADE;
        }
    }
}

// -----------------------------------------------------------------
// VERSAO 1: MEMORIA UNIFICADA (cudaMallocManaged)
// -----------------------------------------------------------------
double run_simulation_unified_memory(int nx, int nz, int nt, int salvar_arquivos, double *time_transfer_out) {
    size_t bytes = (size_t)nx * nz * sizeof(double);
    long total_points = (long)nx * nz;

    double *vel, *u, *u_old, *u_new;

    double t_trans_start = get_time_sec();
    CHECK_CUDA(cudaMallocManaged(&vel, bytes));
    CHECK_CUDA(cudaMallocManaged(&u, bytes));
    CHECK_CUDA(cudaMallocManaged(&u_old, bytes));
    CHECK_CUDA(cudaMallocManaged(&u_new, bytes));

    inicializa_modelo(vel, nx, nz);
    for (long i = 0; i < total_points; i++) {
        u[i] = 0.0;
        u_old[i] = 0.0;
        u_new[i] = 0.0;
    }
    double t_trans_end = get_time_sec();
    *time_transfer_out = t_trans_end - t_trans_start;

    dim3 block(16, 16);
    dim3 grid((nx + block.x - 1) / block.x, (nz + block.y - 1) / block.y);

    int source_id = SZ * nx + SX;
    double f0 = 20.0;

    double start_time = get_time_sec();

    for (int it = 0; it < nt; it++) {
        double t = it * DT;

        wave_kernel<<<grid, block>>>(vel, u, u_old, u_new, nx, nz, DX, DZ, DT);
        inject_source_kernel<<<1, 1>>>(u_new, source_id, t, f0);
        CHECK_CUDA(cudaGetLastError());

        // Alterna os ponteiros
        double *tmp = u_old;
        u_old = u;
        u = u_new;
        u_new = tmp;
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    double end_time = get_time_sec();

    CHECK_CUDA(cudaFree(vel));
    CHECK_CUDA(cudaFree(u));
    CHECK_CUDA(cudaFree(u_old));
    CHECK_CUDA(cudaFree(u_new));

    return end_time - start_time;
}

// -----------------------------------------------------------------
// VERSAO 2: GERENCIAMENTO EXPLICITO DE MEMORIA (cudaMalloc / cudaMemcpy)
// -----------------------------------------------------------------
double run_simulation_explicit_memory(int nx, int nz, int nt, int salvar_arquivos, double *time_transfer_out) {
    size_t bytes = (size_t)nx * nz * sizeof(double);

    // Alocacao no Host
    double *h_vel = (double *)malloc(bytes);
    double *h_u   = (double *)calloc(nx * nz, sizeof(double));
    double *h_u_old = (double *)calloc(nx * nz, sizeof(double));
    double *h_u_new = (double *)calloc(nx * nz, sizeof(double));

    inicializa_modelo(h_vel, nx, nz);

    // Alocacao no Device
    double *d_vel, *d_u, *d_u_old, *d_u_new;
    CHECK_CUDA(cudaMalloc((void **)&d_vel, bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_u, bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_u_old, bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_u_new, bytes));

    double t_trans_start = get_time_sec();
    // Transferencia inicial H2D
    CHECK_CUDA(cudaMemcpy(d_vel, h_vel, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_u, h_u, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_u_old, h_u_old, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_u_new, h_u_new, bytes, cudaMemcpyHostToDevice));
    double t_trans_end = get_time_sec();

    dim3 block(16, 16);
    dim3 grid((nx + block.x - 1) / block.x, (nz + block.y - 1) / block.y);

    int source_id = SZ * nx + SX;
    double f0 = 20.0;

    double start_time = get_time_sec();

    for (int it = 0; it < nt; it++) {
        double t = it * DT;

        wave_kernel<<<grid, block>>>(d_vel, d_u, d_u_old, d_u_new, nx, nz, DX, DZ, DT);
        inject_source_kernel<<<1, 1>>>(d_u_new, source_id, t, f0);

        // Alternancia de ponteiros locais no Device (evita copias de dados entre iteracoes)
        double *tmp = d_u_old;
        d_u_old = d_u;
        d_u = d_u_new;
        d_u_new = tmp;
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    double end_time = get_time_sec();

    // Transferencia final D2H dos resultados (se necessario)
    double t_back_start = get_time_sec();
    CHECK_CUDA(cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost));
    double t_back_end = get_time_sec();

    *time_transfer_out = (t_trans_end - t_trans_start) + (t_back_end - t_back_start);

    // Liberacao da memoria
    free(h_vel); free(h_u); free(h_u_old); free(h_u_new);
    CHECK_CUDA(cudaFree(d_vel));
    CHECK_CUDA(cudaFree(d_u));
    CHECK_CUDA(cudaFree(d_u_old));
    CHECK_CUDA(cudaFree(d_u_new));

    return end_time - start_time;
}

int main(int argc, char **argv) {
    int nx = NX, nz = NZ, nt = NT;
    if (argc >= 3) {
        nx = atoi(argv[1]);
        nz = atoi(argv[2]);
    }
    if (argc >= 4) {
        nt = atoi(argv[3]);
    }

    printf("[i] Malha: %d x %d | Passos: %d\n", nx, nz, nt);
    printf("=============================================================\n");
    printf("RESULTADOS DE DESEMPENHO (CUDA GPU)\n");
    printf("=============================================================\n");

    double t_trans_um = 0.0, t_trans_exp = 0.0;

    double time_um  = run_simulation_unified_memory(nx, nz, nt, 0, &t_trans_um);
    double time_exp = run_simulation_explicit_memory(nx, nz, nt, 0, &t_trans_exp);

    printf("Versao Memoria Unificada (Unified Memory) : %.6f s (Overhead Transf: %.6f s)\n", time_um, t_trans_um);
    printf("Versao Gerenciamento Explicito           : %.6f s (Tempo Transf H2D+D2H: %.6f s)\n", time_exp, t_trans_exp);

    if (time_exp > 0) {
        printf("Diferenca relativa (Exp vs UM)             : %.2fx\n", time_um / time_exp);
    }

    printf("\nExecution completed successfully.\n");
    return 0;
}
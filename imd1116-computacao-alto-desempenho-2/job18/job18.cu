#include <mpi.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define DX 10.0
#define DZ 10.0
#define DT 0.001
#define VELOCIDADE 2000.0
#define F0 20.0
#define PI 3.14159265358979323846

#define TAG_TASK 100
#define TAG_RESULT 200

struct SourceTask {
    int source_id;
    int source_x;
    int source_z;
};

struct SourceResult {
    int source_id;
    int worker_rank;
    double elapsed_s;
    double max_amplitude;
};

__host__ __device__ double ricker(double t, double f0) {
    double t0 = 1.0 / f0;
    double x = PI * f0 * (t - t0);
    return (1.0 - 2.0 * x * x) * exp(-x * x);
}

__global__ void wave_kernel(const double *vel, const double *u,
                            const double *u_old, double *u_new,
                            int nx, int nz, double dx, double dz, double dt) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= 1 && ix < nx - 1 && iz >= 1 && iz < nz - 1) {
        int id = iz * nx + ix;
        double dt2 = dt * dt;

        double d2udx2 =
            (u[id + 1] - 2.0 * u[id] + u[id - 1]) / (dx * dx);
        double d2udz2 =
            (u[id + nx] - 2.0 * u[id] + u[id - nx]) / (dz * dz);

        u_new[id] = 2.0 * u[id] - u_old[id] +
                    vel[id] * vel[id] * dt2 * (d2udx2 + d2udz2);
    }
}

__global__ void inject_source_kernel(double *u_new, int source_id,
                                     double t, double f0) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        u_new[source_id] += ricker(t, f0);
}

static void cuda_require(cudaError_t status, int rank, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Rank %d: CUDA error em %s: %s\n",
                     rank, operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 10);
    }
}

static SourceTask make_task(int source_id, int nx, int nz, int source_count) {
    const int margin = 20;
    int columns = (int)std::ceil(std::sqrt((double)source_count));
    int rows = (source_count + columns - 1) / columns;

    int usable_x = nx - 2 * margin - 1;
    int usable_z = nz - 2 * margin - 1;

    SourceTask task;
    task.source_id = source_id;
    task.source_x = margin;
    task.source_z = margin;

    if (columns > 1)
        task.source_x += (source_id % columns) * usable_x / (columns - 1);
    if (rows > 1)
        task.source_z += (source_id / columns) * usable_z / (rows - 1);

    return task;
}

static SourceResult run_source(const SourceTask& task, int rank,
                               int nx, int nz, int nt) {
    const size_t points = (size_t)nx * (size_t)nz;
    const size_t bytes = points * sizeof(double);

    std::vector<double> h_vel(points, VELOCIDADE);
    std::vector<double> h_final(points, 0.0);

    double *d_vel = nullptr;
    double *d_u = nullptr;
    double *d_u_old = nullptr;
    double *d_u_new = nullptr;

    cuda_require(cudaMalloc((void **)&d_vel, bytes), rank, "cudaMalloc d_vel");
    cuda_require(cudaMalloc((void **)&d_u, bytes), rank, "cudaMalloc d_u");
    cuda_require(cudaMalloc((void **)&d_u_old, bytes), rank, "cudaMalloc d_u_old");
    cuda_require(cudaMalloc((void **)&d_u_new, bytes), rank, "cudaMalloc d_u_new");

    cuda_require(cudaMemcpy(d_vel, h_vel.data(), bytes,
                            cudaMemcpyHostToDevice), rank, "cudaMemcpy velocity");
    cuda_require(cudaMemset(d_u, 0, bytes), rank, "cudaMemset d_u");
    cuda_require(cudaMemset(d_u_old, 0, bytes), rank, "cudaMemset d_u_old");
    cuda_require(cudaMemset(d_u_new, 0, bytes), rank, "cudaMemset d_u_new");

    dim3 block(16, 16);
    dim3 grid((nx + block.x - 1) / block.x,
              (nz + block.y - 1) / block.y);

    int source_index = task.source_z * nx + task.source_x;
    double start = MPI_Wtime();

    for (int it = 0; it < nt; ++it) {
        double t = it * DT;

        wave_kernel<<<grid, block>>>(d_vel, d_u, d_u_old, d_u_new,
                                     nx, nz, DX, DZ, DT);
        inject_source_kernel<<<1, 1>>>(d_u_new, source_index, t, F0);

        double *tmp = d_u_old;
        d_u_old = d_u;
        d_u = d_u_new;
        d_u_new = tmp;
    }

    cuda_require(cudaGetLastError(), rank, "kernel launch");
    cuda_require(cudaDeviceSynchronize(), rank, "cudaDeviceSynchronize");
    double elapsed = MPI_Wtime() - start;

    cuda_require(cudaMemcpy(h_final.data(), d_u, bytes,
                            cudaMemcpyDeviceToHost), rank, "copy final field");

    double max_amplitude = 0.0;
    for (size_t i = 0; i < points; ++i) {
        double value = std::fabs(h_final[i]);
        if (value > max_amplitude)
            max_amplitude = value;
    }

    cuda_require(cudaFree(d_vel), rank, "cudaFree d_vel");
    cuda_require(cudaFree(d_u), rank, "cudaFree d_u");
    cuda_require(cudaFree(d_u_old), rank, "cudaFree d_u_old");
    cuda_require(cudaFree(d_u_new), rank, "cudaFree d_u_new");

    SourceResult result;
    result.source_id = task.source_id;
    result.worker_rank = rank;
    result.elapsed_s = elapsed;
    result.max_amplitude = max_amplitude;
    return result;
}

static void run_worker_experiment(int rank, int nx, int nz, int nt) {
    MPI_Barrier(MPI_COMM_WORLD);

    while (true) {
        SourceTask task;
        MPI_Recv(&task, (int)sizeof(task), MPI_BYTE, 0, TAG_TASK,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (task.source_id < 0)
            break;

        SourceResult result = run_source(task, rank, nx, nz, nt);
        MPI_Send(&result, (int)sizeof(result), MPI_BYTE, 0, TAG_RESULT,
                 MPI_COMM_WORLD);
    }
}

static void run_master_experiment(int size, int nx, int nz, int nt,
                                  int source_count, FILE *csv) {
    int workers = size - 1;
    int next_source = 0;
    int completed = 0;

    std::vector<int> worker_sources(size, 0);
    std::vector<double> worker_time(size, 0.0);
    std::vector<double> worker_max_amplitude(size, 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    /* Distribui a primeira tarefa para cada trabalhador disponível. */
    for (int worker = 1; worker <= workers; ++worker) {
        if (next_source < source_count) {
            SourceTask task = make_task(next_source++, nx, nz, source_count);
            MPI_Send(&task, (int)sizeof(task), MPI_BYTE, worker, TAG_TASK,
                     MPI_COMM_WORLD);
        } else {
            SourceTask stop = {-1, 0, 0};
            MPI_Send(&stop, (int)sizeof(stop), MPI_BYTE, worker, TAG_TASK,
                     MPI_COMM_WORLD);
        }
    }

    /* Cada resultado libera o trabalhador para receber outra tarefa. */
    while (completed < source_count) {
        SourceResult result;
        MPI_Recv(&result, (int)sizeof(result), MPI_BYTE, MPI_ANY_SOURCE,
                 TAG_RESULT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        ++completed;
        worker_sources[result.worker_rank]++;
        worker_time[result.worker_rank] += result.elapsed_s;
        worker_max_amplitude[result.worker_rank] += result.max_amplitude;

        if (next_source < source_count) {
            SourceTask task = make_task(next_source++, nx, nz, source_count);
            MPI_Send(&task, (int)sizeof(task), MPI_BYTE, result.worker_rank,
                     TAG_TASK, MPI_COMM_WORLD);
        } else {
            SourceTask stop = {-1, 0, 0};
            MPI_Send(&stop, (int)sizeof(stop), MPI_BYTE, result.worker_rank,
                     TAG_TASK, MPI_COMM_WORLD);
        }
    }

    /* Garante que todos os trabalhadores receberam STOP antes do próximo teste. */
    MPI_Barrier(MPI_COMM_WORLD);
    double total_time = MPI_Wtime() - start;

    std::printf("Fontes: %d | tempo total: %.6f s | fontes concluidas: %d/%d\n",
                source_count, total_time, completed, source_count);

    for (int worker = 1; worker <= workers; ++worker) {
        double avg_amplitude = worker_sources[worker] > 0
            ? worker_max_amplitude[worker] / worker_sources[worker] : 0.0;

        std::printf("  Worker %d: %d fontes | computacao acumulada: %.6f s\n",
                    worker, worker_sources[worker], worker_time[worker]);

        std::fprintf(csv, "%d,%d,%d,%d,%d,%d,%.9f,%d,%d,%d,%.9f,%.9f\n",
                     source_count, size, workers, nx, nz, nt, total_time,
                     completed, worker, worker_sources[worker],
                     worker_time[worker], avg_amplitude);
    }
    std::fflush(csv);
}

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 3) {
        if (rank == 0)
            std::fprintf(stderr,
                "Job 18 exige pelo menos 3 processos MPI: 1 mestre + 2 trabalhadores.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int nx = 500;
    int nz = 500;
    int nt = 1000;

    if (argc >= 4) {
        nx = std::atoi(argv[1]);
        nz = std::atoi(argv[2]);
        nt = std::atoi(argv[3]);
    }

    if (nx < 64 || nz < 64 || nt < 1) {
        if (rank == 0)
            std::fprintf(stderr, "Use nx,nz >= 64 e nt >= 1.\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    const int source_counts[] = {4, 8, 16, 32, 64};
    const int experiment_count =
        (int)(sizeof(source_counts) / sizeof(source_counts[0]));

    if (rank == 0) {
        std::printf("============================================================\n");
        std::printf("JOB18 - ESCALONADOR MPI LIDER-TRABALHADOR + CUDA\n");
        std::printf("Processos: %d | trabalhadores: %d\n", size, size - 1);
        std::printf("Malha: %d x %d | passos de tempo: %d\n", nx, nz, nt);
        std::printf("============================================================\n");

        std::FILE *csv = std::fopen("data/job18_results.csv", "w");
        if (!csv) {
            std::fprintf(stderr, "Nao foi possivel criar data/job18_results.csv\n");
            MPI_Abort(MPI_COMM_WORLD, 3);
        }

        std::fprintf(csv,
            "source_count,processes,workers,nx,nz,nt,total_time_s,"
            "completed_sources,worker_rank,worker_sources,worker_compute_s,"
            "worker_avg_max_amplitude\n");

        for (int e = 0; e < experiment_count; ++e) {
            std::printf("\n--- Experimento: %d fontes ---\n", source_counts[e]);
            run_master_experiment(size, nx, nz, nt, source_counts[e], csv);
        }

        std::fclose(csv);
        std::printf("\nResultados gravados em data/job18_results.csv\n");
    } else {
        int device_count = 0;
        cuda_require(cudaGetDeviceCount(&device_count), rank, "cudaGetDeviceCount");
        if (device_count < 1) {
            std::fprintf(stderr, "Rank %d: nenhum dispositivo CUDA visivel.\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 4);
        }

        int device = (rank - 1) % device_count;
        cuda_require(cudaSetDevice(device), rank, "cudaSetDevice");

        cudaDeviceProp prop;
        cuda_require(cudaGetDeviceProperties(&prop, device), rank,
                     "cudaGetDeviceProperties");
        std::printf("Worker %d usando GPU %d: %s\n", rank, device, prop.name);

        for (int e = 0; e < experiment_count; ++e) {
            run_worker_experiment(rank, nx, nz, nt);
            MPI_Barrier(MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return 0;
}

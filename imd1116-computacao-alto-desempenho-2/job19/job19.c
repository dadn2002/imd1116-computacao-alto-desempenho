#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>

static void *allocate(size_t count, size_t element_size)
{
    if (count == 0 || element_size == 0 || count > SIZE_MAX / element_size)
        return NULL;

    void *ptr = malloc(count * element_size);
    if (ptr == NULL) {
        fprintf(stderr, "Erro: falha ao alocar memoria.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return ptr;
}

static double value_a(int i, int j)
{
    return (double)(((int64_t)i * 17 + (int64_t)j * 13) % 100) / 100.0;
}

static double value_x(int j)
{
    return (double)((j * 7 + 3) % 100) / 100.0;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    if (argc < 3 || argc > 4) {
        if (rank == 0)
            fprintf(stderr, "Uso: %s M N [repeticoes]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    char *end_m, *end_n, *end_r;
    long parsed_m = strtol(argv[1], &end_m, 10);
    long parsed_n = strtol(argv[2], &end_n, 10);
    long parsed_repeats = (argc == 4) ? strtol(argv[3], &end_r, 10) : 3;

    if (*end_m != '\0' || *end_n != '\0' ||
        (argc == 4 && *end_r != '\0') ||
        parsed_m <= 0 || parsed_n <= 0 ||
        parsed_m > INT_MAX || parsed_n > INT_MAX ||
        parsed_repeats <= 0 || parsed_repeats > INT_MAX ||
        parsed_m % processes != 0 ||
        (uint64_t)parsed_m * (uint64_t)parsed_n > INT_MAX) {
        if (rank == 0) {
            fprintf(stderr,
                "Dimensoes invalidas. M deve ser divisivel por P e M*N <= INT_MAX.\n");
        }
        MPI_Finalize();
        return 1;
    }

    const int M = (int)parsed_m;
    const int N = (int)parsed_n;
    const int repeats = (int)parsed_repeats;
    const int local_rows = M / processes;
    const int local_elements = local_rows * N;
    const size_t matrix_elements = (size_t)M * (size_t)N;

    MPI_Comm node_comm;
    int local_rank, node_count = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                        rank, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    int is_node_leader = (local_rank == 0);
    MPI_Allreduce(&is_node_leader, &node_count, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Comm_free(&node_comm);

    double *A = NULL;
    double *y = NULL;
    double *y_serial = NULL;

    if (rank == 0) {
        A = (double *)allocate(matrix_elements, sizeof(double));
        y = (double *)allocate((size_t)M, sizeof(double));
        y_serial = (double *)allocate((size_t)M, sizeof(double));

        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
                A[(size_t)i * N + j] = value_a(i, j);
    }

    double *x = (double *)allocate((size_t)N, sizeof(double));
    double *local_A = (double *)allocate((size_t)local_elements, sizeof(double));
    double *local_y = (double *)allocate((size_t)local_rows, sizeof(double));

    if (rank == 0) {
        for (int j = 0; j < N; ++j)
            x[j] = value_x(j);

    }

    double serial_time = 0.0;
    if (rank == 0) {
        double serial_start = MPI_Wtime();
        for (int i = 0; i < M; ++i) {
            double sum = 0.0;
            for (int j = 0; j < N; ++j)
                sum += A[(size_t)i * N + j] * x[j];
            y_serial[i] = sum;
        }
        serial_time = MPI_Wtime() - serial_start;
    }
    double parallel_sum = 0.0;
    double max_error = 0.0;

    for (int rep = 0; rep < repeats; ++rep) {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        MPI_Bcast(x, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        MPI_Scatter(A, local_elements, MPI_DOUBLE,
                    local_A, local_elements, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        /* x ja foi distribuido por MPI_Bcast acima. */
        for (int i = 0; i < local_rows; ++i) {
            double sum = 0.0;
            for (int j = 0; j < N; ++j)
                sum += local_A[(size_t)i * N + j] * x[j];
            local_y[i] = sum;
        }

        MPI_Gather(local_y, local_rows, MPI_DOUBLE,
                   y, local_rows, MPI_DOUBLE,
                   0, MPI_COMM_WORLD);

        double local_elapsed = MPI_Wtime() - start;
        double parallel_elapsed = 0.0;
        MPI_Reduce(&local_elapsed, &parallel_elapsed, 1, MPI_DOUBLE,
                   MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            parallel_sum += parallel_elapsed;
            for (int i = 0; i < M; ++i) {
                double error = fabs(y[i] - y_serial[i]);
                if (error > max_error)
                    max_error = error;
            }
        }
    }

    if (rank == 0) {
        double parallel_time = parallel_sum / repeats;
        double speedup = (parallel_time > 0.0) ? serial_time / parallel_time : 0.0;
        double efficiency = speedup / processes;

        printf("%d,%d,%d,%d,%.9f,%.9f,%.6f,%.6f,%.3e\n",
               M, N, processes, node_count, serial_time, parallel_time,
               speedup, efficiency, max_error);
        fflush(stdout);
    }

    free(A);
    free(y);
    free(y_serial);
    free(x);
    free(local_A);
    free(local_y);

    MPI_Finalize();
    return 0;
}

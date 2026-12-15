#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static void process0(unsigned char *buffer, int bytes, int iterations,
                     double *elapsed) {
    unsigned char *reply = malloc((size_t)bytes);
    if (reply == NULL) MPI_Abort(MPI_COMM_WORLD, 1);

    MPI_Request request;
    MPI_Status status;
    double start = MPI_Wtime();

    for (int i = 0; i < iterations; i++) {
        MPI_Irecv(reply, bytes, MPI_BYTE, 1, 100, MPI_COMM_WORLD, &request);
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Rsend(buffer, bytes, MPI_BYTE, 1, 100, MPI_COMM_WORLD);
        MPI_Wait(&request, &status);
    }

    *elapsed = MPI_Wtime() - start;
    free(reply);
}

static void process1(unsigned char *buffer, int bytes, int iterations) {
    MPI_Status status;
    MPI_Request request;

    for (int i = 0; i < iterations; i++) {
        MPI_Irecv(buffer, bytes, MPI_BYTE, 0, 100, MPI_COMM_WORLD, &request);
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Wait(&request, &status);
        MPI_Rsend(buffer, bytes, MPI_BYTE, 0, 100, MPI_COMM_WORLD);
    }
}

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2) {
        if (rank == 0)
            fprintf(stderr, "Execute com exatamente 2 processos MPI.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int sizes[] = {8, 64, 256, 1024, 4096, 16384, 65536,
                   262144, 1048576, 4194304};
    int number_of_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    if (rank == 0)
        printf("message_bytes,iterations,total_time_s,avg_roundtrip_us,bandwidth_MB_s\n");

    for (int s = 0; s < number_of_sizes; s++) {
        int bytes = sizes[s];
        int iterations = bytes <= 1024 ? 20000 :
                         bytes <= 16384 ? 10000 :
                         bytes <= 65536 ? 3000 :
                         bytes <= 262144 ? 1000 :
                         bytes <= 1048576 ? 300 : 100;

        unsigned char *buffer = malloc((size_t)bytes);
        if (buffer == NULL) MPI_Abort(MPI_COMM_WORLD, 1);

        for (int i = 0; i < bytes; i++)
            buffer[i] = (unsigned char)((i * 31 + 7) & 0xff);

        

        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            double elapsed;
            process0(buffer, bytes, iterations, &elapsed);

            printf("%d,%d,%.9f,%.6f,%.3f\n",
                   bytes, iterations, elapsed,
                   elapsed * 1.0e6 / iterations,
                   (2.0 * bytes * iterations / elapsed) / 1.0e6);
            fflush(stdout);
        } else {
            process1(buffer, bytes, iterations);
        }

        
        free(buffer);
    }

    MPI_Finalize();
    return 0;
}

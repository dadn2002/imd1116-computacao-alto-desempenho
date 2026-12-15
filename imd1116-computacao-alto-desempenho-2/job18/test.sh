cat > mpi_test.c <<'EOF'
#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    printf("Hello from rank %d of %d\n", rank, size);

    MPI_Finalize();
    return 0;
}
EOF

/usr/bin/mpicc -O3 mpi_test.c -o mpi_test

srun --partition=amd-512 --time=00:30:00 --ntasks=3 --cpu-bind=none ./mpi_test

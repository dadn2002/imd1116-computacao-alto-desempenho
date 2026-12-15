#include <mpi.h>
#include <stdio.h>
#include <stdbool.h>
#include <stddef.h>

typedef struct {
    int id;
    double coordinates[3];
    char active;
} Particle;

void master_process(int nofworkers) {
        int running_workers = nofworkers;

        while (running_workers > 0) {
                MPI_Status status;
                int dummy_data;

                // MPI_ANY_TAG IS INTERESTING
                MPI_Recv(&dummy_data, 1, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

                int source = status.MPI_SOURCE;
                int tag = status.MPI_TAG;

                if (tag == 100) { // Amount of jobs
                    running_workers--;
                    printf("Worker %d finished. Active workers remaining: %d\n", source, running_workers);
                } else {
                        // Stuff
                }
        }
}

void worker_process(int rank) {
        bool working = true;

        //stuff

        int dummy_data = 0;
        MPI_Send(&dummy_data, 1, MPI_INT, 0, 99, MPI_COMM_WORLD); // Tag 99 = finished
}

int main(int argc, char** argv) {
        MPI_Init(&argc, &argv);
        int world_size, rank;
        MPI_Comm_size(MPI_COMM_WORLD, &world_size);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        // Struct
        int count = 3;
        int blockLengths[3]     = {1, 3, 1}; // single, list, single
        // List of struct types
        MPI_Datatype types[3]   = {MPI_INT, MPI_DOUBLE, MPI_CHAR}

        MPI_Aint offsets[3];
        offsets[0] = offset(Particle, id);
        offsets[1] = offset(Particle, coordinates);
        offsets[2] = offset(Particle, active);

        // Create Datatype for our struct
        MPI_Datatype mpi_particle_type;
        MPI_Type_create_struct(count, blocklengths, offsets, types, &mpi_particle_type);
        MPI_Type_commit(&mpi_particle_type);

        // Initialization
        int nofworkers = world_size - 1;

        if (rank == 0) {
                master_process(nofworkers);
        } else {
                worker_process(rank);
        }

        MPI_Finalize();
        return 0;
}




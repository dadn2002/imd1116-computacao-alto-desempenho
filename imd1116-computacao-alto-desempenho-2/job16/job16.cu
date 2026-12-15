#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

__global__ void vector_sum_kernel(const float* A, const float* B,
                                  float* C, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

    // Grid-stride loop: permite limitar a grid ao número de blocos
    // que mantém os SMs ocupados, sem deixar elementos sem processamento.
    for (; i < n; i += stride) {
        if ((i & 1u) == 0u)
            C[i] = 2.0f * A[i] + B[i];
        else
            C[i] = A[i] + 3.0f * B[i];
    }
}

static double seconds_since(
    const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
}

static int iterations_for(size_t n) {
    if (n <= (1u << 10)) return 2000;
    if (n <= (1u << 20)) return 200;
    return 30;
}

static void cpu_reference(const std::vector<float>& A,
                          const std::vector<float>& B,
                          std::vector<float>& C,
                          double& elapsed) {
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < A.size(); ++i) {
        C[i] = ((i & 1u) == 0u)
            ? 2.0f * A[i] + B[i]
            : A[i] + 3.0f * B[i];
    }
    elapsed = seconds_since(start);
}

struct ConfigResult {
    int block;
    unsigned int grid;
    int active_blocks_per_sm;
    double occupancy_percent;
    double kernel_seconds;
    double h2d_seconds;
    double d2h_seconds;
    double total_seconds;
    double max_error;
    bool correct;
};

static ConfigResult run_configuration(
    const std::vector<float>& A,
    const std::vector<float>& B,
    const std::vector<float>& reference,
    int block_size,
    const cudaDeviceProp& prop,
    int iterations) {

    const size_t n = A.size();
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    const size_t bytes = n * sizeof(float);

    cudaMalloc(&dA, bytes);;
    cudaMalloc(&dB, bytes);;
    cudaMalloc(&dC, bytes);;

    int active_blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, vector_sum_kernel, block_size, 0);;

    // Uma quantidade de blocos residente suficiente para ocupar os SMs.
    // O kernel usa grid-stride loop para cobrir o vetor inteiro.
    size_t needed_blocks = (n + static_cast<size_t>(block_size) - 1) /
                           static_cast<size_t>(block_size);
    size_t occupancy_grid = static_cast<size_t>(prop.multiProcessorCount) *
                            static_cast<size_t>(active_blocks);
    size_t grid_size = std::min(needed_blocks, occupancy_grid);
    grid_size = std::max<size_t>(grid_size, 1);
    grid_size = std::min<size_t>(grid_size,
                                 static_cast<size_t>(prop.maxGridSize[0]));
    const unsigned int grid = static_cast<unsigned int>(grid_size);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);;
    cudaEventCreate(&stop);;

    // Transferência host -> device.
    cudaEventRecord(start);;
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);;
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);;
    cudaEventRecord(stop);;
    cudaEventSynchronize(stop);;
    float h2d_ms = 0.0f;
    cudaEventElapsedTime(&h2d_ms, start, stop);;

    // Aquecimento: excluído da medição.
    vector_sum_kernel<<<grid, block_size>>>(dA, dB, dC, n);
    ;
    cudaDeviceSynchronize();;

    // Média do tempo do kernel em várias execuções.
    cudaEventRecord(start);;
    for (int it = 0; it < iterations; ++it)
        vector_sum_kernel<<<grid, block_size>>>(dA, dB, dC, n);
    ;
    cudaEventRecord(stop);;
    cudaEventSynchronize(stop);;
    float kernel_ms_total = 0.0f;
    cudaEventElapsedTime(&kernel_ms_total, start, stop);;
    const double kernel_seconds =
        (static_cast<double>(kernel_ms_total) / 1000.0) / iterations;

    std::vector<float> output(n);
    cudaEventRecord(start);;
    cudaMemcpy(output.data(), dC, bytes, cudaMemcpyDeviceToHost);;
    cudaEventRecord(stop);;
    cudaEventSynchronize(stop);;
    float d2h_ms = 0.0f;
    cudaEventElapsedTime(&d2h_ms, start, stop);;

    double max_error = 0.0;
    bool correct = true;
    for (size_t i = 0; i < n; ++i) {
        const double error = std::fabs(
            static_cast<double>(output[i]) - reference[i]);
        max_error = std::max(max_error, error);
        if (error > 1e-5) correct = false;
    }

    ConfigResult result{};
    result.block = block_size;
    result.grid = grid;
    result.active_blocks_per_sm = active_blocks;
    result.occupancy_percent =
        100.0 * active_blocks * block_size / prop.maxThreadsPerMultiProcessor;
    result.kernel_seconds = kernel_seconds;
    result.h2d_seconds = h2d_ms / 1000.0;
    result.d2h_seconds = d2h_ms / 1000.0;
    result.total_seconds =
        result.h2d_seconds + result.kernel_seconds + result.d2h_seconds;
    result.max_error = max_error;
    result.correct = correct;

    cudaEventDestroy(start);;
    cudaEventDestroy(stop);;
    cudaFree(dA);;
    cudaFree(dB);;
    cudaFree(dC);;
    return result;
}

int main(int argc, char** argv) {
    std::vector<size_t> sizes = {
        1u << 10,       // pequeno: 1.024 elementos
        1u << 20,       // médio: 1.048.576 elementos
        1u << 24        // grande: 16.777.216 elementos
    };

    if (argc > 1) {
        sizes.clear();
        for (int i = 1; i < argc; ++i) {
            char* end = nullptr;
            unsigned long long value = std::strtoull(argv[i], &end, 10);
            if (!end || *end != '\0' || value == 0) {
                std::fprintf(stderr, "Tamanho inválido: %s\n", argv[i]);
                return EXIT_FAILURE;
            }
            sizes.push_back(static_cast<size_t>(value));
        }
    }

    int device = 0;
    cudaGetDevice(&device);;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);;

    int auto_min_grid = 0;
    int auto_block = 0;
    cudaOccupancyMaxPotentialBlockSize(
        &auto_min_grid, &auto_block, vector_sum_kernel, 0, 0);;

    auto_block = std::max(static_cast<int>(prop.warpSize),
                          std::min(auto_block, prop.maxThreadsPerBlock));
    auto_block = (auto_block / prop.warpSize) * prop.warpSize;

    std::cout << "============================================================\n";
    std::cout << "JOB16 - SOMA DE VETORES CUDA\n";
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "SMs: " << prop.multiProcessorCount << "\n";
    std::cout << "Warp size: " << prop.warpSize << "\n";
    std::cout << "Max threads/block: " << prop.maxThreadsPerBlock << "\n";
    std::cout << "Max threads/SM: " << prop.maxThreadsPerMultiProcessor << "\n";
    std::cout << "Block sugerido pela API de occupancy: " << auto_block << "\n";
    std::cout << "============================================================\n";

    std::ofstream csv("data/job16_results.csv");
    if (!csv) {
        std::cerr << "Não foi possível criar data/job16_results.csv\n";
        return EXIT_FAILURE;
    }
    csv << "n,block_size,grid_size,active_blocks_per_sm,estimated_occupancy_percent,"
           "cpu_s,kernel_s,h2d_s,d2h_s,gpu_total_s,max_error,correct\n";
    csv << std::setprecision(9);

    std::vector<int> blocks = {128, 256, 512, 1024};
    if (std::find(blocks.begin(), blocks.end(), auto_block) == blocks.end())
        blocks.push_back(auto_block);

    for (size_t n : sizes) {
        std::cout << "\n--- Vetor com " << n << " elementos ---\n";
        std::vector<float> A(n), B(n), reference(n);
        std::mt19937 generator(12345);
        std::uniform_real_distribution<float> distribution(-100.0f, 100.0f);
        for (size_t i = 0; i < n; ++i) {
            A[i] = distribution(generator);
            B[i] = distribution(generator);
        }

        double cpu_seconds = 0.0;
        cpu_reference(A, B, reference, cpu_seconds);
        std::cout << "CPU sequencial: " << cpu_seconds << " s\n";
        std::cout << "block,grid,active_blocks/SM,occupancy_est.,kernel_s,H2D_s,D2H_s,total_s,max_error,status\n";

        for (int block : blocks) {
            if (block > prop.maxThreadsPerBlock) continue;
            const int iterations = iterations_for(n);
            ConfigResult r = run_configuration(
                A, B, reference, block, prop, iterations);

            std::cout << r.block << "," << r.grid << ","
                      << r.active_blocks_per_sm << ","
                      << r.occupancy_percent << "%,"
                      << r.kernel_seconds << ","
                      << r.h2d_seconds << ","
                      << r.d2h_seconds << ","
                      << r.total_seconds << ","
                      << r.max_error << ","
                      << (r.correct ? "OK" : "ERRO") << "\n";

            csv << n << "," << r.block << "," << r.grid << ","
                << r.active_blocks_per_sm << ","
                << r.occupancy_percent << ","
                << cpu_seconds << ","
                << r.kernel_seconds << ","
                << r.h2d_seconds << ","
                << r.d2h_seconds << ","
                << r.total_seconds << ","
                << r.max_error << ","
                << (r.correct ? "1" : "0") << "\n";

            if (!r.correct) {
                std::cerr << "Falha de validação para N=" << n
                          << ", bloco=" << block << "\n";
                return EXIT_FAILURE;
            }
        }
    }

    csv.close();
    std::cout << "\nResultados gravados em data/job16_results.csv\n";
    return EXIT_SUCCESS;
}

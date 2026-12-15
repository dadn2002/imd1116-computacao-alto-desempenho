#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <chrono>

#include <cuda_runtime.h>
#include <npp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define BLUR_RADIUS 25
#define BLUR_SIZE (2 * BLUR_RADIUS + 1)

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

/* Mantem exatamente a regra de borda do blur.c: somente pixels existentes
   entram na soma; a quantidade varia nas bordas. */
static void blur_sequential(const unsigned char *src, unsigned char *dst,
                            int width, int height, int channels) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                unsigned int sum = 0;
                unsigned int count = 0;
                for (int dy = -BLUR_RADIUS; dy <= BLUR_RADIUS; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= height) continue;
                    for (int dx = -BLUR_RADIUS; dx <= BLUR_RADIUS; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= width) continue;
                        sum += src[((size_t)ny * width + nx) * channels + c];
                        ++count;
                    }
                }
                dst[((size_t)y * width + x) * channels + c] =
                    (unsigned char)(sum / count);
            }
        }
    }
}

/* Grid 2D: x mapeia colunas e y mapeia linhas.
   Cada thread calcula todos os canais de um pixel. */
__global__ void blur_kernel(const unsigned char *src, unsigned char *dst,
                            int width, int height, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int c = 0; c < channels; ++c) {
        unsigned int sum = 0;
        unsigned int count = 0;
        for (int dy = -BLUR_RADIUS; dy <= BLUR_RADIUS; ++dy) {
            const int ny = y + dy;
            if (ny < 0 || ny >= height) continue;
            for (int dx = -BLUR_RADIUS; dx <= BLUR_RADIUS; ++dx) {
                const int nx = x + dx;
                if (nx < 0 || nx >= width) continue;
                sum += src[((size_t)ny * width + nx) * channels + c];
                ++count;
            }
        }
        dst[((size_t)y * width + x) * channels + c] =
            (unsigned char)(sum / count);
    }
}

/* Replica o tratamento de borda do código original para a faixa externa.
   O miolo (onde a janela 51x51 cabe inteira) fica a cargo do NPP. */
static void blur_edges_cpu(const unsigned char *src, unsigned char *dst,
                           int width, int height, int channels) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (x >= BLUR_RADIUS && x < width - BLUR_RADIUS &&
                y >= BLUR_RADIUS && y < height - BLUR_RADIUS) continue;

            for (int c = 0; c < channels; ++c) {
                unsigned int sum = 0, count = 0;
                for (int dy = -BLUR_RADIUS; dy <= BLUR_RADIUS; ++dy) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= height) continue;
                    for (int dx = -BLUR_RADIUS; dx <= BLUR_RADIUS; ++dx) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= width) continue;
                        sum += src[((size_t)ny * width + nx) * channels + c];
                        ++count;
                    }
                }
                dst[((size_t)y * width + x) * channels + c] =
                    (unsigned char)(sum / count);
            }
        }
    }
}

static void compare_images(const unsigned char *ref, const unsigned char *test,
                           size_t n, const char *label) {
    unsigned long long abs_sum = 0;
    int max_diff = 0;
    size_t different = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = abs((int)ref[i] - (int)test[i]);
        abs_sum += (unsigned)d;
        if (d) ++different;
        if (d > max_diff) max_diff = d;
    }
    printf("  Validacao %-8s: MAE=%.6f | max_diff=%d | pixels_canais_diferentes=%zu/%zu\n",
           label, (double)abs_sum / (double)n, max_diff, different, n);
}

static void run_cuda(const unsigned char *h_src, unsigned char *h_dst,
                     int width, int height, int channels,
                     int block_x, int block_y, double *kernel_s,
                     double *total_s) {
    const size_t bytes = (size_t)width * height * channels;
    unsigned char *d_src = nullptr, *d_dst = nullptr;
    cudaEvent_t start, stop;
    cudaMalloc(&d_src, bytes);
    cudaMalloc(&d_dst, bytes);
    cudaMemcpy(d_src, h_src, bytes, cudaMemcpyHostToDevice);

    dim3 block(block_x, block_y);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    blur_kernel<<<grid, block>>>(d_src, d_dst, width, height, channels);
    cudaGetLastError();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    *kernel_s = ms / 1000.0;

    cudaMemcpy(h_dst, d_dst, bytes, cudaMemcpyDeviceToHost);
    *total_s = 0; // definido pelo cronometro externo abaixo; reservado para interface
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_src);
    cudaFree(d_dst);
}

static void run_npp_rgb(const unsigned char *h_src, unsigned char *h_dst,
                        int width, int height, double *filter_s,
                        double *total_s) {
    const int channels = 3;
    const size_t bytes = (size_t)width * height * channels;
    const int step = width * channels;
    unsigned char *d_src = nullptr, *d_dst = nullptr;
    cudaMalloc(&d_src, bytes);
    cudaMalloc(&d_dst, bytes);
    cudaMemcpy(d_src, h_src, bytes, cudaMemcpyHostToDevice);

    // Inicializa destino com a entrada; a borda sera sobrescrita pela rotina CPU.
    cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice);

    const int inner_w = width - 2 * BLUR_RADIUS;
    const int inner_h = height - 2 * BLUR_RADIUS;
    *filter_s = 0.0;

    if (inner_w > 0 && inner_h > 0) {
        NppiSize roi = { inner_w, inner_h };
        NppiSize mask = { BLUR_SIZE, BLUR_SIZE };
        NppiPoint anchor = { BLUR_RADIUS, BLUR_RADIUS };
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // Os ponteiros iniciam no pixel (25,25), primeiro centro cuja mascara
        // inteira esta dentro da imagem. O destino usa o mesmo deslocamento.
        const size_t offset = ((size_t)BLUR_RADIUS * width + BLUR_RADIUS) * channels;
        cudaEventRecord(start);
        nppiFilterBox_8u_C3R(
            d_src + offset, step, d_dst + offset, step, roi, mask, anchor);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        *filter_s = ms / 1000.0;
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    // Traz o resultado parcial, completa a borda usando a mesma regra sequencial
    // e copia o resultado final para o buffer do host.
    cudaMemcpy(h_dst, d_dst, bytes, cudaMemcpyDeviceToHost);
    blur_edges_cpu(h_src, h_dst, width, height, channels);
    *total_s = 0; // definido pelo cronometro externo abaixo
    cudaFree(d_src);
    cudaFree(d_dst);
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "Uso: %s entrada_imagem saida_prefixo [block_x=16] [block_y=16]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const int block_x = (argc >= 4) ? atoi(argv[3]) : 16;
    const int block_y = (argc >= 5) ? atoi(argv[4]) : 16;
    if (block_x <= 0 || block_y <= 0 || block_x * block_y > 1024) {
        fprintf(stderr, "Dimensoes de bloco invalidas (limite de 1024 threads por bloco).\n");
        return EXIT_FAILURE;
    }

    int width = 0, height = 0, original_channels = 0;
    // Forca RGB para usar uma representacao intercalada C3, suportada pelo NPP.
    unsigned char *input = stbi_load(argv[1], &width, &height, &original_channels, 3);
    if (!input) {
        fprintf(stderr, "Falha ao abrir imagem: %s\n", stbi_failure_reason());
        return EXIT_FAILURE;
    }

    const int channels = 3;
    const size_t bytes = (size_t)width * height * channels;
    unsigned char *seq = (unsigned char*)malloc(bytes);
    unsigned char *cuda_out = (unsigned char*)malloc(bytes);
    unsigned char *npp_out = (unsigned char*)malloc(bytes);
    if (!seq || !cuda_out || !npp_out) {
        fprintf(stderr, "Falha ao alocar memoria no host.\n");
        stbi_image_free(input); free(seq); free(cuda_out); free(npp_out);
        return EXIT_FAILURE;
    }

    printf("Imagem: %d x %d | canais no arquivo: %d | processamento: RGB\n",
           width, height, original_channels);
    printf("Filtro: box %dx%d | bloco CUDA: %dx%d\n",
           BLUR_SIZE, BLUR_SIZE, block_x, block_y);
    printf("CSV: width,height,block_x,block_y,seq_s,cuda_kernel_s,cuda_total_s,npp_filter_s,npp_total_s\n");

    auto t0 = Clock::now();
    blur_sequential(input, seq, width, height, channels);
    auto t1 = Clock::now();
    const double seq_s = seconds(t0, t1);
    printf("Sequencial CPU: %.6f s\n", seq_s);

    double cuda_kernel_s = 0.0, cuda_total_s = 0.0;
    t0 = Clock::now();
    run_cuda(input, cuda_out, width, height, channels, block_x, block_y,
             &cuda_kernel_s, &cuda_total_s);
    t1 = Clock::now();
    cuda_total_s = seconds(t0, t1);
    printf("CUDA kernel: %.6f s | CUDA total (H2D+kernel+D2H+alocacao): %.6f s\n",
           cuda_kernel_s, cuda_total_s);
    compare_images(seq, cuda_out, bytes, "CUDA");

    double npp_filter_s = 0.0, npp_total_s = 0.0;
    t0 = Clock::now();
    run_npp_rgb(input, npp_out, width, height, &npp_filter_s, &npp_total_s);
    t1 = Clock::now();
    npp_total_s = seconds(t0, t1);
    printf("NPP filtro: %.6f s | NPP total (H2D+filtro+D2H+borda CPU+alocacao): %.6f s\n",
           npp_filter_s, npp_total_s);
    compare_images(seq, npp_out, bytes, "NPP");

    if (cuda_total_s > 0.0)
        printf("Speedup CPU/CUDA total: %.2fx\n", seq_s / cuda_total_s);
    if (npp_total_s > 0.0)
        printf("Speedup CPU/NPP total:  %.2fx\n", seq_s / npp_total_s);

    char path[1024];
    snprintf(path, sizeof(path), "%s_sequential.jpg", argv[2]);
    if (!stbi_write_jpg(path, width, height, channels, seq, 95)) {
        fprintf(stderr, "Erro ao salvar %s\n", path); return EXIT_FAILURE;
    }
    snprintf(path, sizeof(path), "%s_cuda.jpg", argv[2]);
    if (!stbi_write_jpg(path, width, height, channels, cuda_out, 95)) {
        fprintf(stderr, "Erro ao salvar %s\n", path); return EXIT_FAILURE;
    }
    snprintf(path, sizeof(path), "%s_npp.jpg", argv[2]);
    if (!stbi_write_jpg(path, width, height, channels, npp_out, 95)) {
        fprintf(stderr, "Erro ao salvar %s\n", path); return EXIT_FAILURE;
    }

    printf("CSV: %d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
           width, height, block_x, block_y, seq_s, cuda_kernel_s,
           cuda_total_s, npp_filter_s, npp_total_s);

    stbi_image_free(input);
    free(seq); free(cuda_out); free(npp_out);
    return EXIT_SUCCESS;
}

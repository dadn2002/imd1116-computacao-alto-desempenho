#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define MAX_NOME 1000000
#define NUM_ARQUIVOS 1000

// #include "imports.h"

// Base code
typedef struct No {
    int arquivo[MAX_NOME];
    int tamanho_arquivo;
    struct No *proximo;
} No;

// Sim
double get_time_sec(void) {
    return omp_get_wtime();
}

// Base code
No* criar_no() {
    No *novo = (No *) malloc(sizeof(No));

    if (novo == NULL) {
        printf("Erro na alocacao de memoria.\n");
        exit(1);
    }

    novo->tamanho_arquivo = 1 + rand() % MAX_NOME;

    for (int i = 0; i < novo->tamanho_arquivo; i++) {
        novo->arquivo[i] = rand() % 10;
    }

    novo->proximo = NULL;

    return novo;
}

// Base code
void inserir(No **lista) {
    No *novo = criar_no();

    if (*lista == NULL) {
        *lista = novo;
        return;
    }

    No *atual = *lista;

    while (atual->proximo != NULL) {
        atual = atual->proximo;
    }

    atual->proximo = novo;
}

// Base code
void imprimir_lista(No *lista) {
    No *atual = lista;
    int numero_arquivo = 1;

    while (atual != NULL) {
        printf("Arquivo %d (tamanho = %d):\n", numero_arquivo, atual->tamanho_arquivo);

        for (int i = 0; i < atual->tamanho_arquivo; i++) {
            printf("%d ", atual->arquivo[i]);
        }

        printf("\n\n");

        atual = atual->proximo;
        numero_arquivo++;
    }
}

// Base code
void liberar_lista(No *lista) {
    No *atual = lista;

    while (atual != NULL) {
        No *temp = atual;
        atual = atual->proximo;
        free(temp);
    }
}

// Funny function
void processar_arquivos_paralelo(No *head, long histograma_global[10], omp_lock_t *lock) {
    No *atual = head;

    #pragma omp parallel
    {
        #pragma omp single
        {
            while (atual != NULL) {
                No *no_arquivo = atual;

                #pragma omp task firstprivate(no_arquivo) // Spam de tasks
                {
                    long histograma_local[10] = {0};

                    for (int i = 0; i < no_arquivo->tamanho_arquivo; i++) {
                        int digito = no_arquivo->arquivo[i];
                        if (digito >= 0 && digito <= 9) {
                            histograma_local[digito]++;
                        }
                    }

                    omp_set_lock(lock); // Lock e atualização do vetor global sem atomics
                    for (int d = 0; d < 10; d++) {
                        histograma_global[d] += histograma_local[d];
                    }
                    omp_unset_lock(lock);
                    // Tem um pequeno problema que é um alocamento de memória para guardar essas variáveis...
                    // NOTA: Verificar se operação atomica usa menos instruções assembly
                }

                atual = atual->proximo;
            }
        }
    }
}

// For comparation
void processar_arquivos_sequencial(No *head, long histograma_global[10]) {
    // return;

    No *atual = head;

    while (atual != NULL) {
        for (int i = 0; i < atual->tamanho_arquivo; i++) {
            int digito = atual->arquivo[i];
            if (digito >= 0 && digito <= 9) {
                histograma_global[digito]++;
            }
        }
        atual = atual->proximo;
    }
}

// This format is better
void reason_as_text(void) {
    int show_reason = 0;
    char buffer[10];

    printf("\nPress S/Y to see explanation! ");
    if (fgets(buffer, sizeof(buffer), stdin) != NULL) {
        if (buffer[0] == 's' || buffer[0] == 'S' || buffer[0] == 'y' || buffer[0] == 'Y') {
            show_reason = 1;
        }
    }

    if (!show_reason) {
        return;
    }

    printf("======================= HARDCODED EXPLANATION =======================");

    printf("[1] Programação Regular vs Irregular:\n");
    printf("    - Programação Regular possui estruturas previsíveis (matrizes)\n");
    printf("      com iterações continuas e independentes ('#pragma omp for' resolve).\n");
    printf("    - O problema é IRREGULAR com uma lista encadeada e o tamanho\n");
    printf("       de cada arquivo varia.\n\n");

    printf("[2] Criação e Execução de Tasks ('#pragma omp task'):\n");
    printf("    - Uma única thread ('#pragma omp single') percorre a lista encadeada e\n");
    printf("      instancia uma task para cada nó. As demais threads do pool capturam e\n");
    printf("      executam essas tasks em paralelo conforme ficam disponíveis.\n");
    printf("    OBS: Um questionamento interessante é o que o '#pragma omp task' cria na memória hmm\n\n");

    printf("[3] Processamento de Estrutura Encadeada:\n");
    printf("    - Não é possível utilizar '#pragma omp for' diretamente em listas encadeadas\n");
    printf("      devido à ausência de iteradores de acesso aleatório. O modelo de tasks\n");
    printf("      cria um bloco para cada arquivo e a execução total é paralelizada.\n\n");

    printf("[4] Acesso Concorrente e Exclusão Mútua com Locks Explícitos (omp_lock_t):\n");
    printf("    - Como múltiplas tasks acessam simultaneamente o vetor 'histograma_global',\n");
    printf("      ocorreria race condition sem sincronização. Utilizam-se as funções\n");
    printf("      'omp_set_lock' e 'omp_unset_lock' para garantir que apenas uma thread\n");
    printf("      atualize o vetor compartilhado por vez. (No atomic :c)\n\n");

    printf("[5] Sincronização, Conclusão e Impacto no Desempenho:\n");
    printf("    - O uso de um histograma_local dentro de cada task faz com que a variável\n");
    printf("      global so seja travada uma única vez por arquivo.\n");
    printf("    - A conclusão de todas as tasks é garantida pela barreira implícita no final\n");
    printf("      da região paralela (`#pragma omp single`).\n");

    printf("[X] BONUS\n");
    printf("    - Como esperado, MAX_NOME alto faz com que este método seja mais rápido");

    printf("=============================================================================\n");
}

int main(int argc, char *argv[]) {
    No *lista = NULL;

    srand(time(NULL));

    printf("Iniciando Processamento de Arquivos Paralelo (OpenMP Tasks & Locks)\n");

    for (int i = 0; i < NUM_ARQUIVOS; i++) {
        inserir(&lista);
    }

    printf("\n--- Conteúdo da Lista Encadeada de Arquivos ---\n"); 
    // imprimir_lista(lista);

    // New stuff (Funny one)
    long hist_seq[10] = {0};
    long hist_par[10] = {0};

    // 1. Execução Sequencial
    double start_seq = get_time_sec();
    processar_arquivos_sequencial(lista, hist_seq);
    double end_seq = get_time_sec();
    double time_seq = end_seq - start_seq;

    // 2. Execução Paralela
    omp_lock_t lock;
    omp_init_lock(&lock);

    double start_par = get_time_sec();
    processar_arquivos_paralelo(lista, hist_par, &lock);
    double end_par = get_time_sec();
    double time_par = end_par - start_par;

    omp_destroy_lock(&lock);

    printf("\n=============================================================\n");
    printf("RESULTADOS DE DESEMPENHO\n");
    printf("=============================================================\n");
    printf("Tempo Sequencial : %.6f segundos\n", time_seq);
    printf("Tempo Paralelo   : %.6f segundos\n", time_par);
    if (time_par > 0) {
        printf("Speedup          : %.2fx\n", time_seq / time_par);
    }

    printf("\n=============================================================\n");
    printf("HISTOGRAMA GLOBAL DE OCORRÊNCIAS (0 a 9)\n");
    printf("=============================================================\n");
    printf("Digito | Sequencial | Paralelo | Status\n");
    printf("-------+------------+----------+---------\n");
    for (int i = 0; i < 10; i++) {
        printf("   %d   | %10ld | %8ld | %s\n", 
               i, hist_seq[i], hist_par[i], 
               (hist_seq[i] == hist_par[i]) ? "OK" : "ERRO");
    }

    reason_as_text();

    liberar_lista(lista);

    return 0;
}
/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ gcc -fopenmp job9/potato.c -o job9/potato; ./job9/potato 
Iniciando Processamento de Arquivos Paralelo (OpenMP Tasks & Locks)

--- Conteúdo da Lista Encadeada de Arquivos ---

=============================================================
RESULTADOS DE DESEMPENHO
=============================================================
Tempo Sequencial : 2.803259 segundos
Tempo Paralelo   : 0.401823 segundos
Speedup          : 6.98x

=============================================================
HISTOGRAMA GLOBAL DE OCORRÊNCIAS (0 a 9)
=============================================================
Digito | Sequencial | Paralelo | Status
-------+------------+----------+---------
   0   |   49915204 | 49915204 | OK
   1   |   49906061 | 49906061 | OK
   2   |   49914467 | 49914467 | OK
   3   |   49926694 | 49926694 | OK
   4   |   49911886 | 49911886 | OK
   5   |   49917334 | 49917334 | OK
   6   |   49924660 | 49924660 | OK
   7   |   49924862 | 49924862 | OK
   8   |   49917658 | 49917658 | OK
   9   |   49910120 | 49910120 | OK
*/
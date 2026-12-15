#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>

#define NUM_THREADS 4
#define INCREMENTOS 1000000

int contador = 0;
pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER; // Initializing the magic mutex type

void *incrementar(void *arg) {
    for (int i = 0; i < INCREMENTOS; i++) {
        pthread_mutex_lock(&lock); // Semaphore greenlight
        contador++;
        pthread_mutex_unlock(&lock); // Semaphore redlight
    }
    return NULL;
}

int main() {
    pthread_t threads[NUM_THREADS];

    printf("Contador inicial: %d\n", contador);

    // Criar as threads
    for (int i = 0; i < NUM_THREADS; i++) {
        int erro = pthread_create(
            &threads[i],
            NULL,
            incrementar,
            NULL
        );
        if (erro != 0) {
            fprintf(stderr, "Erro ao criar thread\n");
            exit(EXIT_FAILURE);
        }
    }

    // Esperar todas as threads
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL);
    }

    pthread_mutex_destroy(&lock); // Releasing the mutex type
    printf("\nContador final: %d\n", contador);

    return 0;
}

// HARDCODED EXPLANATION
/*
Mesma situação do anterior, porém aqui por ser explicitamente criado threads diferentes para
fazer a mesma coisa (Na anterior, fork() cria processos isolados) um dos problemas já é resol-
vido. Para resolver o problema de read/write sobre mesmo endereço, foi colocado um tipo mutex
da pthread.h que resolve essa situação (ainda que não goste de não saber como isto é tratado
dentro da equivalente ntdll/kernel32 no linux...) com método de bloqueio/proteção de acesso
ao primeiro processo que tenta a operação, o método semaforo.

Outras ideias seria colocar uma operação atômica (mesma da anterior), visto que a situação do
acesso de memória já esta tratado por pthread_create (Equivalente a NtOpenProcess da ntdll)...
Mas por questões de praticidade isto é o suficiente.

Consultar: 
    pthread.h               - https://pubs.opengroup.org/onlinepubs/7908799/xsh/pthread.h.html
                            - https://pubs.opengroup.org/onlinepubs/7908799/xsh/systypes.h.html
*/

/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ ./job3.2_solved/potato
Contador inicial: 0

Contador final: 4000000
*/

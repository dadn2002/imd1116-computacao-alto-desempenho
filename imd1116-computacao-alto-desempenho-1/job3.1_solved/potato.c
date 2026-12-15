#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>

#define NUM_PROCESSOS 4
#define INCREMENTOS 1000000

#include <sys/mman.h>  // Function for turning contador into a shared memory pointer location
int *contador; // The new variable pointer

int main() {
    contador = mmap(NULL, sizeof(int), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    *contador = 0; // Pass the args to allow it to be read/write and shared (Recommend view doc)

    printf("Contador inicial: %d\n", *contador); // It is a pointer now
    for (int i = 0; i < NUM_PROCESSOS; i++) {

        pid_t pid = fork();
        if (pid < 0) {
            perror("Erro ao criar processo");
            exit(EXIT_FAILURE);
        }
        if (pid == 0) {
            // Código executado pelo processo filho
            for (int j = 0; j < INCREMENTOS; j++) {
                __sync_fetch_and_add(contador, 1); // Atomic operation, without mutex/semaphore
            }
            printf("Filho %d: contador = %d\n", getpid(), *contador); // Pointer
            exit(EXIT_SUCCESS);
        }
    }
    // Processo pai espera todos os filhos
    for (int i = 0; i < NUM_PROCESSOS; i++) {
        wait(NULL);
    }

    printf("\nContador no processo pai: %d\n", *contador);
    return 0;
}


// HARDCODED EXPLANATION
/*
As alterações foram pontuais, nas funções utilizadas e mudança de DWORD contador -> LPVOID contador.
Integer -> Ponteiro, como já esta comentado nas linhas acima.... (O problema é a função fork()..)

A solução inicial que tinha comentado em sala é o suficiente aqui, a questão era como implementar
corretamente sem utilizar as bibliotecas do windows... Equivalencia com a kernel32 seria com:
CreateFileMappingA e MapViewOfFile, alocando memória externa e a passando para espaço do processo.
CreateProcessA para criar os threads (cria um processo "filho" do executavel principal, não necessariamente é um thread)
InterlockedIncrement incremento atômico, pode dar _aligned_maloc e outros tipos de erro...
WaitForMultipleObjects, travando seguimento do processo enquanto os Threads não tiverem terminado

Parte interessante é que como pode ser passado diretamente o endereço de memória devido MapViewOfFile,
não é necessário chamar NtOpenProcess/NtReadProcessMemory de forma direta pelas equivalentes da Kernel32,
talvez MapViewOfFile use as mesmas syscalls ao final de tudo mas não realizei essa verificação...

Consultar: 
    mmap                    - https://man7.org/linux/man-pages/man2/mmap.2.html
    __sync_fetch_and_add    - https://www.ibm.com/docs/en/xl-c-aix/13.1.0?topic=functions-sync-fetch-add
    InterlockedIncrement    - https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-interlockedincrement

CODE CORRECTED (Simplesmente foi jogado no gemini a conversão, por ser uma breve curiosidade)
BASE64 - Ver potato2.txt
*/

/*
dadn@dadn-Lenovo-IdeaPad-S145-15API:~/Desktop/dev/imd_course/imd1116-computacao-alto-desempenho$ ./job3.1_solved/potato
Contador inicial: 0
Filho 25422: contador = 3958372
Filho 25421: contador = 3978267
Filho 25420: contador = 3996629
Filho 25419: contador = 4000000

Contador no processo pai: 4000000

*/


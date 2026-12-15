#pragma once

//#include <windows.h>
//#include <winternl.h>
#include <stdio.h>

#define okay(msg, ...)  printf("[+] " msg "\n", ##__VA_ARGS__)
#define warn(msg, ...)  printf("[-] " msg "\n", ##__VA_ARGS__)
#define info(msg, ...)  printf("[i] " msg "\n", ##__VA_ARGS__)
#define debug(msg, ...) printf("[%] " msg "\n", ##__VA_ARGS__)

//#define viruspayload MessageBoxW(NULL, L"Hello", L"Whos There", MB_ICONEXCLAMATION)

void clear_screen(void) {
#if defined(_WIN32) || defined(_WIN64)
    // Windows
    system("cls");
#elif defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    // Linux
    system("clear");
#else
    // Fallback
    printf("\033[H\033[2J");
    fflush(stdout);
#endif
}
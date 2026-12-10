#include <windows.h>

static DWORD WINAPI worker(LPVOID started) {
  SetEvent((HANDLE)started);
  Sleep(INFINITE);
  return 0;
}

int main(int argc, char **argv) {
  HANDLE started = CreateEventW(NULL, TRUE, FALSE, NULL);
  HANDLE thread = CreateThread(NULL, 0, worker, started, 0, NULL);
  WaitForSingleObject(started, INFINITE);
  SuspendThread(thread);

  if (argc >= 3) {
    HANDLE ready = CreateFileA(argv[1], GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, NULL);
    if (ready != INVALID_HANDLE_VALUE)
      CloseHandle(ready);
    while (GetFileAttributesA(argv[2]) == INVALID_FILE_ATTRIBUTES)
      Sleep(10);
  }

  return (int)ResumeThread(thread); // break here
}

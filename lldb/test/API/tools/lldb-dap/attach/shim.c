#include "attach.h"
#include <stdio.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <program> [args...]\n", argv[0]);
    return 1;
  }
  lldb_enable_attach();
  execvp(argv[1], argv + 1);
  perror("execvp");
  return 1;
}

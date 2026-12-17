#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  char *memory = malloc(64);
  memset(memory, '-', 64);
  return 0; // break here
}

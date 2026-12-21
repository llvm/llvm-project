#include <assert.h>
#include <stdio.h>

int recurse(int x) {
  if (x <= 1)
    return 1;                // recurse end
  return recurse(x - 1) + x; // recurse call
}

static void check(int value) {
  assert(value == 0 && "value is not zero"); // breakpoint
}

int main(int argc, char const *argv[]) {
  if (argc > 1) {
    check(argc);
    return 0;
  }
  recurse(40); // recurse invocation
  return 0;
}

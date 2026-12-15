#include <stdio.h>

// A weak undefined symbol, whose name is in the Bloom filter.
extern int bloom_filter_undefined_symbol __attribute__((weak));

int bloom_filter_test_function(int i) { return i * 3; }

int main(int argc, char const *argv[]) {
  if (&bloom_filter_undefined_symbol)
    return bloom_filter_undefined_symbol;
  // printf is an undefined symbol on ELF and a trampoline symbol on Mach-O.
  printf("%d\n", bloom_filter_test_function(argc));
  return 0;
}

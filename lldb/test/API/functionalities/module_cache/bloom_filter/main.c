#include <stdio.h>

// Nothing defines this.  It is weak, so unlike other undefined symbols, its
// name is in a.out's Bloom filter.
extern int bloom_filter_undefined_symbol __attribute__((weak));

int bloom_filter_test_function(int i) { return i * 3; }

int main(int argc, char const *argv[]) {
  if (&bloom_filter_undefined_symbol)
    return bloom_filter_undefined_symbol;
  // printf is an undefined symbol on ELF and a trampoline symbol on Mach-O,
  // so it isn't in a.out's Bloom filter.
  printf("%d\n", bloom_filter_test_function(argc));
  return 0;
}

#include "bitfields.h"

int main(void) {
  struct StructWithBitfields bits = {1, 5, -3, 0x1234567890ULL, 'z'};
  return bits.a + bits.b + bits.c + bits.tail; // break here
}

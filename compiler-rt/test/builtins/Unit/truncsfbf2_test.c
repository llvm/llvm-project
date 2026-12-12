// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: librt_has_truncsfbf2

#include <stdint.h>
#include <stdio.h>
#include <string.h>

__bf16 __truncsfbf2(float);

static int test(uint32_t input, uint16_t expected) {
  float value;
  uint16_t actual;
  memcpy(&value, &input, sizeof(value));
  __bf16 result = __truncsfbf2(value);
  memcpy(&actual, &result, sizeof(actual));
  if (actual != expected) {
    printf("%08x: got %04x, expected %04x\n", input, actual, expected);
    return 1;
  }
  return 0;
}

int main(void) {
  if (test(0x7f810000, 0x7fc1) || test(0x7f810001, 0x7fc1) ||
         test(0xff810000, 0xffc1) || test(0x7fc10000, 0x7fc1) ||
         test(0x7f800000, 0x7f80) || test(0xff800000, 0xff80) ||
         test(0x00000000, 0x0000) || test(0x80000000, 0x8000) ||
         test(0x3f800000, 0x3f80) || test(0x00010000, 0x0001))
    return 1;

  // All exactly representable values round-trip, except that signaling NaNs
  // become quiet NaNs.
  for (uint32_t bits = 0; bits <= UINT16_MAX; ++bits) {
    uint16_t expected = (uint16_t)bits;
    if ((bits & 0x7f80) == 0x7f80 && (bits & 0x7f) != 0)
      expected |= 0x40;
    if (test(bits << 16, expected))
      return 1;
  }
  return 0;
}

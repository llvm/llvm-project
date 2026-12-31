#include <cstdint>

int main() {
  constexpr uint32_t gprs[] = {
      0x00010203, // r3
      0x10111213, // r4
      0x20212223, // r5
      0x30313233, // r6
      0x40414243, // r7
      0x50515253, // r8
      0x60616263, // r9
      0x70717273, // r10
      0x80818283, // ctr
  };

  asm volatile("lwz      11, 32(%0)\n\t"
               "mtctr    11\n\t"
               "lwz      3,  0(%0)\n\t"
               "lwz      4,  4(%0)\n\t"
               "lwz      5,  8(%0)\n\t"
               "lwz      6,  12(%0)\n\t"
               "lwz      7,  16(%0)\n\t"
               "lwz      8,  20(%0)\n\t"
               "lwz      9,  24(%0)\n\t"
               "lwz      10, 28(%0)\n\t"
               "\n\t"
               "trap\n\t"
               :
               : "b"(gprs)
               : "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "ctr");

  return 0;
}

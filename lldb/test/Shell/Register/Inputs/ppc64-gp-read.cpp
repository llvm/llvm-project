#include <cstdint>

struct alignas(16) vec_t {
  uint64_t a, b;
};

int main() {
  constexpr uint64_t gprs[] = {
      0x0001020304050607, // r3
      0x1011121314151617, // r4
      0x2021222324252627, // r5
      0x3031323334353637, // r6
      0x4041424344454647, // r7
      0x5051525354555657, // r8
      0x6061626364656667, // r9
      0x7071727374757677, // r10
      0x8081828384858687, // ctr
  };

  // Big-endian, so each vector holds its bytes in this order.
  constexpr vec_t vecs[] = {
      {0x0001020304050607, 0x08090a0b0c0d0e0f},
      {0x1011121314151617, 0x18191a1b1c1d1e1f},
      {0x2021222324252627, 0x28292a2b2c2d2e2f},
      {0x3031323334353637, 0x38393a3b3c3d3e3f},
  };

  asm volatile("ld       11, 64(%0)\n\t"
               "mtctr    11\n\t"
               "ld       3,  0(%0)\n\t"
               "ld       4,  8(%0)\n\t"
               "ld       5,  16(%0)\n\t"
               "ld       6,  24(%0)\n\t"
               "ld       7,  32(%0)\n\t"
               "ld       8,  40(%0)\n\t"
               "ld       9,  48(%0)\n\t"
               "ld       10, 56(%0)\n\t"
               "\n\t"
               "lvx      0, 0, %1\n\t"
               "lvx      1, 0, %2\n\t"
               "lvx      2, 0, %3\n\t"
               "lvx      3, 0, %4\n\t"
               "\n\t"
               "trap\n\t"
               :
               : "b"(gprs), "r"(&vecs[0]), "r"(&vecs[1]), "r"(&vecs[2]), "r"(&vecs[3])
               : "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "ctr", "v0", "v1", "v2", "v3");

  return 0;
}

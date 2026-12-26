// RUN: %clang_tysan -O0 %s -o %t && %run %t >%t.out 2>&1
// RUN: FileCheck %s < %t.out

// The shadow of an interior byte leads back to the first byte of its object.
// Check that nothing crashes if that byte is by now inside another object.

#include <stdio.h>
#include <string.h>

typedef double Pair __attribute__((vector_size(16), aligned(8)));

int main() {
  double a[3];
  *(Pair *)(a + 1) = (Pair){1, 1}; // Bytes 8 to 23.
  *(Pair *)a = (Pair){2, 2};       // Bytes 0 to 15.
  printf("a[2] = %g\n", a[2]);

  double b[2], c[3];
  *(Pair *)b = (Pair){3, 3};
  *(Pair *)c = (Pair){4, 4};
  memmove(c + 2, b + 1, sizeof(double)); // Starts inside the object at b.
  printf("c[2] = %g\n", c[2]);

  return 0;
}

// CHECK-NOT: TypeSanitizer
// CHECK: a[2] = 1
// CHECK-NEXT: c[2] = 3
// CHECK-NOT: TypeSanitizer

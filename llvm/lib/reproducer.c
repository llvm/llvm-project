/* Reconstructed from the issue reproducer supplied in conversation. */
typedef char v2i8 __attribute__((ext_vector_type(2)));
v2i8 c;
void f(char *pa, char *pb, char *po) {
  v2i8 a;
  for (int i = 0; i < 2; i++) {
    a[i] = pa[i];
    c = pb[i];
  }
  v2i8 x = __builtin_shufflevector((v2i8)7, __builtin_shufflevector(a, c, 0, 3), 2, 0);
  v2i8 r = __builtin_elementwise_clzg(x, __builtin_shufflevector(a, c, 3, 2))
    - (__builtin_shufflevector(c, a) - (a << 1));
  for (int i = 0; i < 2; i++) po[i] = r[i];
}
char A[2], B[2], O[2];
int main(void) {
  A[1] = 1;
  f(A, B, O);
  if (O[1] != 7) __builtin_abort();
  return 0;
}

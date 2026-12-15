int main() {
  constexpr double fprs[] = {
      0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
  };

  asm volatile("lfd      0, 0(%0)\n\t"
               "lfd      1, 8(%0)\n\t"
               "lfd      2, 16(%0)\n\t"
               "lfd      3, 24(%0)\n\t"
               "lfd      4, 32(%0)\n\t"
               "lfd      5, 40(%0)\n\t"
               "lfd      6, 48(%0)\n\t"
               "lfd      7, 56(%0)\n\t"
               "\n\t"
               "trap\n\t"
               :
               : "b"(fprs)
               : "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7");

  return 0;
}

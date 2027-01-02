static inline __attribute__((always_inline)) int twice(int a) { return a * 2; }

int outer(int a) { return twice(a) + 1; }

int main() { return outer(3); }

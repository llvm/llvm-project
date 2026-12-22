static int total = 5;
static int count;

__attribute__((noinline)) static int scale(int x) { return x * 3; }

int b(int x) {
  total += x;
  return scale(x) + ++count + total;
}

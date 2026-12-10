__attribute__((visibility("hidden"))) int total = 1;
static int count;

__attribute__((noinline)) static int scale(int x) { return x * 2; }

int a(int x) { return scale(x) + ++count + total; }

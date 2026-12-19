typedef int WeakResult;
__attribute__((weak, noinline)) WeakResult action(void) { return 22; }

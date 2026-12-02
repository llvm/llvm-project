typedef int StrongResult;
__attribute__((noinline)) StrongResult action(void) { return 11; }
int library_call(void) { return action(); }

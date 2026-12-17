int implementation(void) { return 42; }

static int (*resolve(void))(void) { return implementation; }

int chosen(void) __attribute__((ifunc("resolve")));

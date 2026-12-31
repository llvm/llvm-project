int implementation(void) { return 42; }

static int (*resolve(void))(void) { return implementation; }

int chosen(void) __attribute__((ifunc("resolve")));

int split_implementation(void) __attribute__((section("ifunc_impl")));
int split_implementation(void) { return 7; }

static int (*split_resolve(void))(void) { return split_implementation; }

int split_chosen(void) __attribute__((ifunc("split_resolve")));

extern int external_implementation(void);

static int (*external_resolve(void))(void) { return external_implementation; }

int external_chosen(void) __attribute__((ifunc("external_resolve")));

static int __attribute__((noinline)) local_function(int x) { return x + 1; }

int main(int argc, char **argv) { return local_function(argc); }

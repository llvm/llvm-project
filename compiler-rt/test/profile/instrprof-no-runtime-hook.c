// Check that an instrumented binary can be built without linking the profile
// runtime.

// RUN: %clang_profgen -mllvm -instrprof-runtime-hook=false -noprofilelib -o %t %s

int main(int argc, char *argv[]) { return argc > 1; }

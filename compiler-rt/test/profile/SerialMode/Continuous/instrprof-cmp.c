// Compare profile in default and continuous serial modes

// RUN: %clang_profgen -o %t -O3 %s
// RUN: env LLVM_PROFILE_FILE=%t%%s%%c.1.profraw %run %t 2>&1 | %python %S/../Inputs/extract_profraw.py 1
// RUN: env LLVM_PROFILE_FILE=%t.2.profraw %run %t
// RUN: llvm-profdata merge -text %t.1.profraw -o %t.1.proftxt
// RUN: llvm-profdata merge -text %t.2.profraw -o %t.2.proftxt
// RUN: diff -u %t.1.proftxt %t.2.proftxt

int begin(int i) {
  if (i)
    return 0;
  return 1;
}

int end(int i) {
  if (i)
    return 0;
  return 1;
}

int main(int argc, const char *argv[]) {
  begin(0);
  end(1);

  if (argc)
    return 0;
  return 1;
}

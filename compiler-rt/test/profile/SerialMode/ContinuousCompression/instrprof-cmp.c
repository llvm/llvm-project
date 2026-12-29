// REQUIRES: zlib

// Compare profile in continuous serial mode with and without compression

// RUN: %clang_profgen -o %t -O3 %s
// RUN: %clang_profgen -o %t.lz -O3 %s -lz
// RUN: env LLVM_PROFILE_FILE=%t%%s%%c.profraw %run %t 2>&1 | %python %S/../Inputs/extract_profraw.py 1
// RUN: env LLVM_PROFILE_FILE=%t.lz%%s%%c.profraw %run %t.lz 2>&1 | %python %S/../Inputs/extract_profraw.py -z 1
// RUN: llvm-profdata merge -text %t.profraw -o %t.proftxt
// RUN: llvm-profdata merge -text %t.lz.profraw -o %t.lz.proftxt
// RUN: diff -u %t.proftxt %t.lz.proftxt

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

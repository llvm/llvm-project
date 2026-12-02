# REQUIRES: x86
## String table offsets are 32 bits wide. With -no-deduplicate-symbol-strings,
## each of the 4096 copies of big.o adds its own copy of a 1 MiB local symbol
## name, so the string table exceeds 4 GiB.
# RUN: rm -rf %t && mkdir %t
# RUN: %python -c "print('_' + 'a' * 0xfffff + ':')" > %t/big.s
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/big.s -o %t/big.o
# RUN: %python -c "import sys; print((sys.argv[1] + chr(10)) * 4096, end='')" \
# RUN:   %t/big.o > %t/filelist
# RUN: not %lld -dylib -no-deduplicate-symbol-strings -filelist %t/filelist \
# RUN:   -o %t/out 2>&1 | FileCheck %s

# CHECK: error: string table size {{[0-9]+}} exceeds 4 GiB

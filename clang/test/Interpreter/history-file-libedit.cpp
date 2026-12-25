// REQUIRES: libedit

// RUN: printf 'int x = 42;\n\%\%quit\n' | clang-repl -history-file=%t.hist > /dev/null
// RUN: FileCheck %s < %t.hist

// CHECK: _HiStOrY_V2_
// CHECK: 42

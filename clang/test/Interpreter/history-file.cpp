// Test that clang-repl exposes an option to choose the history file location.

// RUN: clang-repl --help | FileCheck %s

// CHECK: --history-file=<path>

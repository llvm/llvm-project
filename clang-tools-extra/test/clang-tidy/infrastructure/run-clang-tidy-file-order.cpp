// RUN: rm -rf %t
// RUN: mkdir %t
// RUN: sed 's|test_dir|%/S/Inputs/run-clang-tidy-file-order|g' %S/Inputs/run-clang-tidy-file-order/template.json > %t/compile_commands.json
// RUN: %run_clang_tidy -j 1 -p %t -checks=-*,misc-unused-using-decls 2>&1 | FileCheck %s

// Files start largest first, counting a file once for each of its compile
// commands. c.cpp is smaller than a.cpp, but it has three compile commands.
// CHECK: [1/3]{{.*[/\\]}}b.cpp
// CHECK: [2/3]{{.*[/\\]}}c.cpp
// CHECK: [3/3]{{.*[/\\]}}a.cpp

// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --output=%t --pretty-json %s -- 2>&1 | FileCheck %s
// RUN: FileCheck %s --check-prefix=JSON --input-file=%t/json/GlobalNamespace/index.json

// Clang keeps the invalid struct below, with the enum as its parent. This used
// to crash clang-doc, which does not support an enum as a parent.

enum class E { Value };

struct E::S {};
// CHECK: error: no struct named 'S' in 'E'

// JSON: "Name": "E"

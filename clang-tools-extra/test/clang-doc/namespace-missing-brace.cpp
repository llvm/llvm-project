// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --output=%t --format=json --pretty-json %s -- 2>&1 | FileCheck %s
// RUN: FileCheck %s --check-prefix=NAMED --input-file=%t/json/named/index.json
// RUN: FileCheck %s --check-prefix=ANON --input-file=%t/json/named/@nonymous_namespace/index.json

// CHECK-COUNT-2: error: expected '}'

// NAMED: "Name": "named"
// ANON: "Name": "S"

namespace named {
namespace {
struct S {};

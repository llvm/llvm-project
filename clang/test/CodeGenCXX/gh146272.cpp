// RUN: %clang_cc1 -triple=x86_64-unknown-linux-gnu -std=c++20 -emit-llvm -o - %s | FileCheck %s

// Clang used to crash (and, without assertions, read the wrong field) when a
// C++20 class-type non-type template parameter object had padding between its
// fields.

namespace GH146272 {
struct Config {
  unsigned char a = 0xAA;
  unsigned int b = 0xBBBBBBBB;
  unsigned char c = 0xCC;
  unsigned char d = 0xDD;
  unsigned char e = 0xEE;
};

template <Config Conf> void foo() {
  [](auto &&) {}(Conf.e);
}

void use() { foo<{}>(); }
} // namespace GH146272

// `e` is at offset 10: a (1) + padding (3) + b (4) + c (1) + d (1).
// CHECK-LABEL: define {{.*}} @_ZN8GH1462723fooIXtlNS_6Config
// CHECK: getelementptr {{.*}}(i8, ptr @_ZTAXtlN8GH1462726Config{{.*}}, i64 10)

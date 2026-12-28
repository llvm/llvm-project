// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm \
// RUN:   -fodr-type-check -o - | FileCheck --check-prefix=ENTRY %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -DVARIANT -emit-llvm \
// RUN:   -fodr-type-check -o - | FileCheck --check-prefix=ENTRY %s

// The recorded ODR hash must depend on the underlying type: extract it from
// both variants and confirm the two values differ.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm \
// RUN:   -fodr-type-check -o - | grep '_ZTS8OdrColor' \
// RUN:   | sed -E 's/.*i32 (-?[0-9]+), !""}$/\1/' > %t.hash
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -DVARIANT -emit-llvm \
// RUN:   -fodr-type-check -o - | grep '_ZTS8OdrColor' \
// RUN:   | sed -E 's/.*i32 (-?[0-9]+), !""}$/\1/' > %t.varhash
// RUN: not diff %t.hash %t.varhash

// A defining enum with an external name is added to the ODR table under its
// mangled type name. The TypeLayout hash checks the underlying
// type, but excludes enumerators.
enum OdrColor
#ifdef VARIANT
    : long
#endif
{ Red, Green, Blue };

OdrColor pick() { return Green; }

// ENTRY: !{{[0-9]+}} = !{!"_ZTS8OdrColor", !"{{[^"]+}}", i32 {{[0-9]+}}, i32 {{-?[0-9]+}}, !""}

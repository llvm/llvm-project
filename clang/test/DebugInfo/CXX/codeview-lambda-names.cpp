// RUN: %clang_cc1 -triple x86_64-windows-msvc -debug-info-kind=limited -gcodeview -emit-llvm -std=c++11 -o - %s | FileCheck --check-prefix MSVC %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -debug-info-kind=limited -gcodeview -emit-llvm -std=c++11 -o - %s | FileCheck --check-prefix MINGW %s

// Lambdas in a function body have no mangling number, so their CodeView
// names use IDs that are assigned when the type is mangled. Make sure each
// lambda gets its own name rather than all of them sharing the first one.

int main() {
  auto l1 = [](int v) { return v + 1; };
  auto l2 = [](int v) { return v + 2; };
  return l1(1) + l2(2);
}

// MSVC:      !DICompositeType(tag: DW_TAG_class_type, name: "<lambda_0>"
// MSVC-SAME:     identifier: ".?AV<lambda_0>@?0??main@@9@"
// MSVC:      !DICompositeType(tag: DW_TAG_class_type, name: "<lambda_1>"
// MSVC-SAME:     identifier: ".?AV<lambda_1>@?0??main@@9@"

// MINGW:      !DICompositeType(tag: DW_TAG_class_type, name: "<lambda0>"
// MINGW-SAME:     identifier: "_ZTSZ4mainE3$_0"
// MINGW:      !DICompositeType(tag: DW_TAG_class_type, name: "<lambda1>"
// MINGW-SAME:     identifier: "_ZTSZ4mainE3$_1"

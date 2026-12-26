// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -debug-info-kind=limited -emit-llvm -std=c++11 -o - %s | FileCheck --check-prefix LINUX %s
// RUN: %clang_cc1 -triple x86_64-windows-msvc -debug-info-kind=limited -gcodeview -emit-llvm -std=c++11 -o - %s | FileCheck --check-prefix MSVC %s
// RUN: %clang_cc1 -triple x86_64-uefi -debug-info-kind=limited -gcodeview -emit-llvm -std=c++11 -o - %s | FileCheck --check-prefix MSVC %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -debug-info-kind=limited -gcodeview -emit-llvm -std=c++11 -o - %s | FileCheck --check-prefix MINGW %s

int main(int argc, char* argv[], char* arge[]) {
  //
  // LINUX:      [[TYPE_OF_ONE:![0-9]+]] = distinct !DICompositeType(
  // LINUX-SAME:     tag: DW_TAG_structure_type
  // LINUX-NOT:      name:
  // LINUX-NOT:      identifier:
  // LINUX-SAME:     )
  //
  // MSVC:       [[TYPE_OF_ONE:![0-9]+]] = distinct !DICompositeType
  // MSVC-SAME:      tag: DW_TAG_structure_type
  // MSVC-SAME:      name: "<unnamed-type-one>"
  // MSVC-SAME:      identifier: ".?AU<unnamed-type-one>@?1??main@@9@"
  // MSVC-SAME:      )
  //
  // MINGW:      [[TYPE_OF_ONE:![0-9]+]] = distinct !DICompositeType
  // MINGW-SAME:     tag: DW_TAG_structure_type
  // MINGW-SAME:     name: "<unnamed-type-one>"
  // MINGW-SAME:     identifier: "_ZTSZ4mainE3$_0"
  // MINGW-SAME:     )


  //
  // LINUX:      [[TYPE_OF_TWO:![0-9]+]] = distinct !DICompositeType(
  // LINUX-SAME:     tag: DW_TAG_structure_type
  // LINUX-NOT:      name:
  // LINUX-NOT:      identifier:
  // LINUX-SAME:     )
  //
  // MSVC:       [[TYPE_OF_TWO:![0-9]+]] = distinct !DICompositeType
  // MSVC-SAME:      tag: DW_TAG_structure_type
  // MSVC-SAME:      name: "<unnamed-type-two>"
  // MSVC-SAME:      identifier: ".?AU<unnamed-type-two>@?2??main@@9@"
  // MSVC-SAME:      )
  //
  // MINGW:      [[TYPE_OF_TWO:![0-9]+]] = distinct !DICompositeType
  // MINGW-SAME:     tag: DW_TAG_structure_type
  // MINGW-SAME:     name: "<unnamed-type-two>"
  // MINGW-SAME:     identifier: "_ZTSZ4mainE3$_1"
  // MINGW-SAME:     )


  //
  // LINUX:      [[TYPE_OF_THREE:![0-9]+]] = distinct !DICompositeType(
  // LINUX-SAME:     tag: DW_TAG_structure_type
  // LINUX-SAME:     name: "named"
  // LINUX-NOT:      identifier:
  // LINUX-SAME:     )
  //
  // MSVC:       [[TYPE_OF_THREE:![0-9]+]] = distinct !DICompositeType
  // MSVC-SAME:      tag: DW_TAG_structure_type
  // MSVC-SAME:      name: "named"
  // MSVC-SAME:      identifier: ".?AUnamed@?1??main@@9@"
  // MSVC-SAME:      )
  //
  // MINGW:      [[TYPE_OF_THREE:![0-9]+]] = distinct !DICompositeType
  // MINGW-SAME:     tag: DW_TAG_structure_type
  // MINGW-SAME:     name: "named"
  // MINGW-SAME:     identifier: "_ZTSZ4mainE5named"
  // MINGW-SAME:     )

  //
  // LINUX:      [[TYPE_OF_FOUR:![0-9]+]] = distinct !DICompositeType(
  // LINUX-SAME:     tag: DW_TAG_class_type
  // LINUX-NOT:      name:
  // LINUX-NOT:      identifier:
  // LINUX-SAME:     )
  //
  // MSVC:       [[TYPE_OF_FOUR:![0-9]+]] = distinct !DICompositeType
  // MSVC-SAME:      tag: DW_TAG_class_type
  // MSVC-SAME:      name: "<lambda_0>"
  // MSVC-SAME:      identifier: ".?AV<lambda_0>@?0??main@@9@"
  // MSVC-SAME:      )
  //
  // MINGW:      [[TYPE_OF_FOUR:![0-9]+]] = distinct !DICompositeType
  // MINGW-SAME:     tag: DW_TAG_class_type
  // MINGW-SAME:     name: "<lambda2>"
  // MINGW-SAME:     identifier: "_ZTSZ4mainE3$_2"
  // MINGW-SAME:     )


  // In CodeView, the LF_MFUNCTION entry for "bar()" refers to the forward
  // reference of the unnamed struct. Visual Studio requires a unique
  // identifier to match the LF_STRUCTURE forward reference to the definition.
  //
  struct { void bar() {} } one;
  //
  // LINUX:      !{{[0-9]+}} = !DILocalVariable(name: "one"
  // LINUX-SAME:     type: [[TYPE_OF_ONE]]
  // LINUX-SAME:     )
  //
  // MSVC:       !{{[0-9]+}} = !DILocalVariable(name: "one"
  // MSVC-SAME:      type: [[TYPE_OF_ONE]]
  // MSVC-SAME:      )
  //
  // MINGW:      !{{[0-9]+}} = !DILocalVariable(name: "one"
  // MINGW-SAME:     type: [[TYPE_OF_ONE]]
  // MINGW-SAME:     )


  // In CodeView, the LF_POINTER entry for "ptr2unnamed" refers to the forward
  // reference of the unnamed struct. Visual Studio requires a unique
  // identifier to match the LF_STRUCTURE forward reference to the definition.
  //
  struct { int bar; } two = { 42 };
  int decltype(two)::*ptr2unnamed = &decltype(two)::bar;
  //
  // LINUX:      !{{[0-9]+}} = !DILocalVariable(name: "two"
  // LINUX-SAME:     type: [[TYPE_OF_TWO]]
  // LINUX-SAME:     )
  //
  // MSVC:       !{{[0-9]+}} = !DILocalVariable(name: "two"
  // MSVC-SAME:      type: [[TYPE_OF_TWO]]
  // MSVC-SAME:      )
  //
  // MINGW:      !{{[0-9]+}} = !DILocalVariable(name: "two"
  // MINGW-SAME:     type: [[TYPE_OF_TWO]]
  // MINGW-SAME:     )


  // In DWARF, named structures which are not externally visibile do not
  // require an identifier.  In CodeView, named structures are given an
  // identifier.
  //
  struct named { int bar; int named::* p2mem; } three = { 42, &named::bar };
  //
  // LINUX:      !{{[0-9]+}} = !DILocalVariable(name: "three"
  // LINUX-SAME:     type: [[TYPE_OF_THREE]]
  // LINUX-SAME:     )
  //
  // MSVC:       !{{[0-9]+}} = !DILocalVariable(name: "three"
  // MSVC-SAME:      type: [[TYPE_OF_THREE]]
  // MSVC-SAME:      )
  //
  // MINGW:      !{{[0-9]+}} = !DILocalVariable(name: "three"
  // MINGW-SAME:     type: [[TYPE_OF_THREE]]
  // MINGW-SAME:     )


  // In CodeView, the LF_MFUNCTION entry for the lambda "operator()" routine
  // refers to the forward reference of the unnamed LF_CLASS for the lambda.
  // Visual Studio requires a unique identifier to match the forward reference
  // of the LF_CLASS to its definition.
  //
  auto four = [argc](int i) -> int { return argc == i ? 1 : 0; };
  //
  // LINUX:      !{{[0-9]+}} = !DILocalVariable(name: "four"
  // LINUX-SAME:     type: [[TYPE_OF_FOUR]]
  // LINUX-SAME:     )
  //
  // MSVC:       !{{[0-9]+}} = !DILocalVariable(name: "four"
  // MSVC-SAME:      type: [[TYPE_OF_FOUR]]
  // MSVC-SAME:      )
  //
  // MINGW:      !{{[0-9]+}} = !DILocalVariable(name: "four"
  // MINGW-SAME:     type: [[TYPE_OF_FOUR]]
  // MINGW-SAME:     )

  return 0;
}

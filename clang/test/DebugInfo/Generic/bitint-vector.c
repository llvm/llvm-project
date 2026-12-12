// RUN: %clang_cc1 -emit-llvm -debug-info-kind=limited -triple x86_64-unknown-linux-gnu %s -o - | FileCheck %s

typedef unsigned _BitInt(3) u3;
typedef u3 v10u3 __attribute__((ext_vector_type(10)));
typedef u3 v24u3 __attribute__((ext_vector_type(24)));

v10u3 g10;
v24u3 g24;

// CHECK: !DIDerivedType(tag: DW_TAG_typedef, name: "v24u3"{{.*}}baseType: ![[V24:[0-9]+]])
// CHECK: ![[V24]] = !DICompositeType(tag: DW_TAG_array_type, baseType: ![[CHAR:[0-9]+]], size: 128, flags: DIFlagVector, elements: ![[E16:[0-9]+]])
// CHECK: ![[CHAR]] = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
// CHECK: ![[E16]] = !{![[S16:[0-9]+]]}
// CHECK: ![[S16]] = !DISubrange(count: 16)
// CHECK: !DIDerivedType(tag: DW_TAG_typedef, name: "v10u3"{{.*}}baseType: ![[V10:[0-9]+]])
// CHECK: ![[V10]] = !DICompositeType(tag: DW_TAG_array_type, baseType: ![[CHAR]], size: 32, flags: DIFlagVector, elements: ![[E4:[0-9]+]])
// CHECK: ![[E4]] = !{![[S4:[0-9]+]]}
// CHECK: ![[S4]] = !DISubrange(count: 4)

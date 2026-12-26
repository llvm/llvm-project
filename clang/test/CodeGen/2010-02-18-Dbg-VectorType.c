// RUN: %clang -emit-llvm -S -O0 -g %s -o - | FileCheck %s

// CHECK: !DIDerivedType(tag: DW_TAG_typedef, name: "float4", {{.*}}baseType: ![[VEC:[0-9]+]])
// CHECK: ![[VEC]] = !DICompositeType(tag: DW_TAG_array_type, {{.*}}size: 128, flags: DIFlagVector

typedef float float4 __attribute__((vector_size(16)));

int main(void){
  volatile float4 x = (float4) { 0.0f, 1.0f, 2.0f, 3.0f };
  x += x;
  return 0;
}


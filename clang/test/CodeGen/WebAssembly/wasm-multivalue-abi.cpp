// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +multivalue \
// RUN:   -std=c++20 %s -emit-llvm -o - | FileCheck %s

// Verify the C++ rules for the `wasm_multivalue` calling convention from the
// WebAssembly tool-conventions ItaniumLikeC++ABI.md. Function numbering
// follows the examples in the specification.

struct Empty23 {};

// An empty C++ class passed or returned by value is ignored in the "C"
// convention, even though its size is nonzero.
// CHECK-LABEL: define void @_Z3f237Empty23()
Empty23 f23(Empty23 x) { return x; }

// An ordinary class-type member is not ignored merely because its type is
// empty, so Member23 is passed and returned indirectly in the "C"
// convention...
struct Member23 { Empty23 e; };
// CHECK-LABEL: define void @_Z10f23_member8Member23(ptr {{.*}}sret(%struct.Member23) {{.*}}, ptr {{.*}}byval(%struct.Member23)
Member23 f23_member(Member23 x) { return x; }

// ...but under wasm-multivalue it flattens to no fields and is classified as
// the empty sequence.
// CHECK-LABEL: define wasm_multivalue void @_Z13f23_member_mv8Member23()
__attribute__((wasm_multivalue))
Member23 f23_member_mv(Member23 x) { return x; }

// Non-virtual base subobjects are flattened together with the fields of the
// complete object.
struct Base24 { int a; };
struct Derived24 : Base24 { int b; };
// CHECK-LABEL: define wasm_multivalue { i32, i32 } @_Z3f249Derived24(i32 {{.*}}, i32
__attribute__((wasm_multivalue))
Derived24 f24(Derived24 x) { return x; }

// An empty base contributes no fields.
struct EmptyBase24 : Empty23 { int value; };
// CHECK-LABEL: define wasm_multivalue i32 @_Z9f24_empty11EmptyBase24(i32
__attribute__((wasm_multivalue))
EmptyBase24 f24_empty(EmptyBase24 x) { return x; }

// A pointer to a member function is classified as its pointer and adjustment
// components, which are two 4-byte integer fields that do not share a unit.
struct Owner25 { void method(); };
using Method25 = void (Owner25::*)();
// CHECK-LABEL: define wasm_multivalue { i32, i32 } @_Z3f25M7Owner25FvvE(i32 {{.*}}, i32
__attribute__((wasm_multivalue))
Method25 f25(Method25 x) { return x; }

// A pointer to a data member is classified as ptrdiff_t.
using DataMember25 = int (Owner25::*);
// CHECK-LABEL: define wasm_multivalue i32 @_Z8f25_dataM7Owner25i(i32
__attribute__((wasm_multivalue))
DataMember25 f25_data(DataMember25 x) { return x; }

// Potentially-overlapping ([[no_unique_address]]) members fail to flatten.
struct Overlapping28 { [[no_unique_address]] Empty23 e; int value; };
// CHECK-LABEL: define wasm_multivalue void @_Z3f2813Overlapping28(ptr {{.*}}sret(%struct.Overlapping28) {{.*}}, ptr {{.*}}byval(%struct.Overlapping28)
__attribute__((wasm_multivalue))
Overlapping28 f28(Overlapping28 x) { return x; }

// Fields from distinct base subobjects are bit-packed together.
struct Left29 { unsigned short a; };
struct Right29 { unsigned short b; };
struct Multi29 : Left29, Right29 {};
// CHECK-LABEL: define wasm_multivalue i32 @_Z3f297Multi29(i32
__attribute__((wasm_multivalue))
Multi29 f29(Multi29 x) { return x; }

// Fields retain their offsets within the complete object, including a field
// allocated in the base subobject's tail padding.
struct PadBase30 { int x; char y; PadBase30() {} };
struct Reuse30 : PadBase30 { char z; };
// CHECK-LABEL: define wasm_multivalue i64 @_Z3f307Reuse30(i64
__attribute__((wasm_multivalue))
Reuse30 f30(Reuse30 x) { return x; }

// Classes with virtual bases fail to flatten.
struct VBase { int a; };
struct VDerived : virtual VBase { int b; };
// CHECK-LABEL: define wasm_multivalue void @_Z12virtual_base8VDerived(ptr {{.*}}sret(%struct.VDerived)
__attribute__((wasm_multivalue))
VDerived virtual_base(VDerived x) { return x; }

// Types that are non-trivial for the purposes of calls are passed and
// returned indirectly.
struct NonTrivial {
  int a;
  NonTrivial(const NonTrivial &);
  NonTrivial() = default;
};
// CHECK-LABEL: define wasm_multivalue void @_Z11non_trivial10NonTrivial(ptr {{.*}}sret(%struct.NonTrivial) {{.*}}, ptr {{.*}}%x)
__attribute__((wasm_multivalue))
NonTrivial non_trivial(NonTrivial x) { return x; }

// A reference member is passed as a pointer to its referent.
struct Ref { int &r; };
// CHECK-LABEL: define wasm_multivalue {{.*}}i32 @_Z9referenceR3RefS_(ptr {{.*}}, i32
__attribute__((wasm_multivalue))
int reference(Ref &y, Ref x) { return x.r; }

// Empty members may shift an integer unit's base to an offset that is not a
// multiple of 4; the unit's value still covers only its fields' bytes.
struct Shifted32 { Empty23 pad[2]; unsigned short a; unsigned int b; };
// CHECK-LABEL: define wasm_multivalue i48 @_Z3f329Shifted32(i48
__attribute__((wasm_multivalue))
Shifted32 f32(Shifted32 x) { return x; }

// A value whose offset lies within the bytes of the preceding value's type
// (here, the i64 unit based at offset 2 reaches into the i32 unit at offset
// 8) is classified INDIRECT.
struct Overlap33 { Empty23 pad[2]; unsigned short a; unsigned int b; unsigned int c; };
// CHECK-LABEL: define wasm_multivalue void @_Z3f339Overlap33(ptr {{.*}}sret(%struct.Overlap33) {{.*}}, ptr {{.*}}byval(%struct.Overlap33)
__attribute__((wasm_multivalue))
Overlap33 f33(Overlap33 x) { return x; }

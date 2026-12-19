// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +multivalue \
// RUN:   %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,CHECK32
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -target-feature +multivalue \
// RUN:   %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,CHECK64

// Verify that the `wasm_multivalue` calling convention implements the
// wasm-multivalue classification described in the WebAssembly
// tool-conventions BasicCABI.md: aggregates are flattened into their leaf
// scalar fields, consecutive integer fields are bit-packed into i32/i64
// units based on their in-memory offsets, and floating-point fields are
// passed as individual f32/f64 values. Parameters needing more than 2
// integer or 4 floating-point values, and results needing more than 100
// values, are passed indirectly. Function numbering follows the examples in
// the specification.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

// CHECK-LABEL: define wasm_multivalue void @f1mv()
__attribute__((wasm_multivalue))
void f1mv(void) {}

// CHECK-LABEL: define wasm_multivalue i32 @f2mv(float {{.*}}, double {{.*}})
__attribute__((wasm_multivalue))
int f2mv(float a, double b) { return (int)(a + b); }

// CHECK-LABEL: define wasm_multivalue i128 @f3mv(fp128
__attribute__((wasm_multivalue))
__int128 f3mv(long double x) { return (__int128)x; }

struct Foo4 { };
union Bar4 { };

// CHECK-LABEL: define wasm_multivalue void @f4mv()
__attribute__((wasm_multivalue))
union Bar4 f4mv(struct Foo4 x) { union Bar4 r; return r; }

struct Foo5 { int a; };
union Bar5 { int a; };

// CHECK-LABEL: define wasm_multivalue i32 @f5mv(i32
__attribute__((wasm_multivalue))
union Bar5 f5mv(struct Foo5 x) { union Bar5 r; r.a = x.a; return r; }

struct Foo6 { int a; int b; };

// CHECK-LABEL: define wasm_multivalue { i32, i32 } @f6mv(i32 {{.*}}, i32 {{.*}})
__attribute__((wasm_multivalue))
struct Foo6 f6mv(struct Foo6 x) { return x; }

// 32-bit integer fields are not packed together.
struct Foo7 { int a; int b; };
// CHECK-LABEL: define wasm_multivalue { i32, i32 } @f7(i32 {{.*}}, i32 {{.*}})
__attribute__((wasm_multivalue))
struct Foo7 f7(struct Foo7 x) { return x; }

// CHECK-LABEL: define wasm_multivalue i128 @f8()
__attribute__((wasm_multivalue))
__int128 f8(void) { return 1; }

// Four 8-bit integer fields are bit-packed into a single i32 unit.
struct Rgba9 { uint8_t r; uint8_t g; uint8_t b; uint8_t a; };
// CHECK-LABEL: define wasm_multivalue i32 @f9(i32
__attribute__((wasm_multivalue))
struct Rgba9 f9(struct Rgba9 x) { return x; }

// Array elements are flattened and bit-packed like ordinary fields.
struct Pixel10 { uint16_t channels[4]; };
// CHECK-LABEL: define wasm_multivalue i64 @f10(i64
__attribute__((wasm_multivalue))
struct Pixel10 f10(struct Pixel10 x) { return x; }

// Floating-point fields are passed as individual values, never bit-packed.
struct Vec11 { float x; float y; float z; float w; };
// CHECK-LABEL: define wasm_multivalue { float, float, float, float } @f11(float {{.*}}, float {{.*}}, float {{.*}}, float {{.*}})
__attribute__((wasm_multivalue))
struct Vec11 f11(struct Vec11 x) { return x; }

// id/flags/next share one i64 unit; scale is a separate f32.
struct Entity12 { float scale; uint16_t id; uint16_t flags; uint32_t next; };
// CHECK-LABEL: define wasm_multivalue { float, i64 } @f12(float {{.*}}, i64
__attribute__((wasm_multivalue))
struct Entity12 f12(struct Entity12 x) { return x; }

// A multi-member union of at most 8 bytes whose members all flatten to
// integer fields is a single integer field covering its size.
union Bits13 { uint32_t word; uint8_t bytes[4]; };
// CHECK-LABEL: define wasm_multivalue i32 @f13(i32
__attribute__((wasm_multivalue))
union Bits13 f13(union Bits13 x) { return x; }

// More than 2 integer values: passed indirectly, but returned directly.
struct Big14 { uint64_t a; uint64_t b; uint64_t c; };
// CHECK-LABEL: define wasm_multivalue { i64, i64, i64 } @f14(ptr {{.*}}byval(%struct.Big14)
__attribute__((wasm_multivalue))
struct Big14 f14(struct Big14 x) { return x; }

// 32-bit array elements remain separate values.
struct Pair15 { uint32_t values[2]; };
// CHECK-LABEL: define wasm_multivalue { i32, i32 } @f15(i32 {{.*}}, i32
__attribute__((wasm_multivalue))
struct Pair15 f15(struct Pair15 x) { return x; }

// More than 2 integer values: passed indirectly, but returned directly.
struct Triple16 { uint32_t values[3]; };
// CHECK-LABEL: define wasm_multivalue { i32, i32, i32 } @f16(ptr {{.*}}byval(%struct.Triple16)
__attribute__((wasm_multivalue))
struct Triple16 f16(struct Triple16 x) { return x; }

// The channels share an i64 unit; tag starts a new i32 unit.
struct Pixel17 { uint16_t channels[4]; uint32_t tag; };
// CHECK-LABEL: define wasm_multivalue { i64, i32 } @f17(i64 {{.*}}, i32
__attribute__((wasm_multivalue))
struct Pixel17 f17(struct Pixel17 x) { return x; }

// a and b share an i64 unit with a padding gap between them; c uses an i32.
struct Mixed18 { uint16_t a; uint32_t b; uint16_t c; };
// CHECK-LABEL: define wasm_multivalue { i64, i32 } @f18(i64 {{.*}}, i32
__attribute__((wasm_multivalue))
struct Mixed18 f18(struct Mixed18 x) { return x; }

// On wasm32 the pointer and length share an integer unit; on wasm64 the
// 8-byte pointer fills a unit by itself.
struct Buffer19 { void *data; uint16_t length; };
// CHECK32-LABEL: define wasm_multivalue i64 @f19(i64
// CHECK64-LABEL: define wasm_multivalue { i64, i32 } @f19(i64 {{.*}}, i32
__attribute__((wasm_multivalue))
struct Buffer19 f19(struct Buffer19 x) { return x; }

// An enum is classified as its underlying integer type.
enum Wide20 { wide_value = 1LL << 40 };
// CHECK-LABEL: define wasm_multivalue i64 @f20(i64
__attribute__((wasm_multivalue))
enum Wide20 f20(enum Wide20 x) { return x; }

// _Complex float flattens to two f32 fields.
// CHECK-LABEL: define wasm_multivalue { float, float } @f21(float {{.*}}, float
__attribute__((wasm_multivalue))
float _Complex f21(float _Complex x) { return x; }

// The argument exceeds the 4-value floating-point parameter limit, but the
// result is within the 100-value result limit.
struct Hundred26 { float values[100]; };
// CHECK-LABEL: define wasm_multivalue { float, float{{.*}} @f26(ptr {{.*}}byval(%struct.Hundred26)
__attribute__((wasm_multivalue))
struct Hundred26 f26(struct Hundred26 x) { return x; }

// Both the argument and result exceed their respective limits.
struct HundredOne27 { float values[101]; };
// CHECK-LABEL: define wasm_multivalue void @f27(ptr {{.*}}sret(%struct.HundredOne27) {{.*}}, ptr {{.*}}byval(%struct.HundredOne27)
__attribute__((wasm_multivalue))
struct HundredOne27 f27(struct HundredOne27 x) { return x; }

// An integer unit covering only the three bytes of the object is loaded as a
// narrow integer; it is still a single i32 wasm value.
struct Three31 { uint8_t a; uint8_t b; uint8_t c; };
// CHECK-LABEL: define wasm_multivalue i24 @f31(i24
__attribute__((wasm_multivalue))
struct Three31 f31(struct Three31 x) { return x; }

// A long double field is treated as two consecutive 8-byte integer fields.
struct Quad32 { long double ld; };
// CHECK-LABEL: define wasm_multivalue { i64, i64 } @f32(i64 {{.*}}, i64
__attribute__((wasm_multivalue))
struct Quad32 f32(struct Quad32 x) { return x; }

// A gap left by alignment padding separates the units.
struct Gap33 { uint16_t a; double d; };
// CHECK-LABEL: define wasm_multivalue { i32, double } @f33(i32 {{.*}}, double
__attribute__((wasm_multivalue))
struct Gap33 f33(struct Gap33 x) { return x; }

// _Complex long double needs four integer values: the argument is passed
// indirectly, and the result is returned as four i64 values.
// CHECK-LABEL: define wasm_multivalue { i64, i64, i64, i64 } @f34(ptr {{.*}}byval({ fp128, fp128 })
__attribute__((wasm_multivalue))
long double _Complex f34(long double _Complex x) { return x; }

// Integer and floating-point parameter limits are independent.
struct Mix35 { uint64_t a; uint64_t b; float f[4]; };
// CHECK-LABEL: define wasm_multivalue { i64, i64, float, float, float, float } @f35(i64 {{.*}}, i64 {{.*}}, float {{.*}}, float {{.*}}, float {{.*}}, float
__attribute__((wasm_multivalue))
struct Mix35 f35(struct Mix35 x) { return x; }

// Three integer values exceed the integer parameter limit.
struct Mix36 { uint32_t a[3]; float f; };
// CHECK-LABEL: define wasm_multivalue { i32, i32, i32, float } @f36(ptr {{.*}}byval(%struct.Mix36)
__attribute__((wasm_multivalue))
struct Mix36 f36(struct Mix36 x) { return x; }

// _BitInt fields are packed according to their memory sizes.
struct Bits37 { _BitInt(24) a; _BitInt(7) b; };
// CHECK-LABEL: define wasm_multivalue i64 @f37(i64
__attribute__((wasm_multivalue))
struct Bits37 f37(struct Bits37 x) { return x; }

// Unnamed bit-fields alone do not contribute values.
struct Pad38 { int : 4; };
// CHECK-LABEL: define wasm_multivalue void @f38()
__attribute__((wasm_multivalue))
struct Pad38 f38(struct Pad38 x) { return x; }

// _Complex double flattens to two f64 fields.
// CHECK-LABEL: define wasm_multivalue { double, double } @complex_double(double {{.*}}, double
__attribute__((wasm_multivalue))
_Complex double complex_double(_Complex double x) { return x; }

// Nested aggregates are flattened recursively.
struct Nested { struct Foo6 inner; };
// CHECK-LABEL: define wasm_multivalue { i32, i32 } @nested(i32 {{.*}}, i32
__attribute__((wasm_multivalue))
struct Nested nested(struct Nested x) { return x; }

// Bit-fields fail to flatten.
struct Bitfield { int a : 4; int b : 4; };
// CHECK-LABEL: define wasm_multivalue void @bitfield(ptr {{.*}}sret(%struct.Bitfield)
__attribute__((wasm_multivalue))
struct Bitfield bitfield(void) { struct Bitfield r = {0, 0}; return r; }

// Packing that misaligns a field fails to flatten.
struct __attribute__((packed)) Packed { uint8_t a; uint32_t b; };
// CHECK-LABEL: define wasm_multivalue void @packed(ptr {{.*}}sret(%struct.Packed) {{.*}}, ptr {{.*}}byval(%struct.Packed)
__attribute__((wasm_multivalue))
struct Packed packed(struct Packed x) { return x; }

struct __attribute__((packed)) PackedArray { uint8_t c; uint32_t a[1]; };
// CHECK-LABEL: define wasm_multivalue void @packed_array(ptr {{.*}}sret(%struct.PackedArray) {{.*}}, ptr {{.*}}byval(%struct.PackedArray)
__attribute__((wasm_multivalue))
struct PackedArray packed_array(struct PackedArray x) { return x; }

struct __attribute__((packed)) PackedElement { uint8_t c; uint32_t i; };
struct __attribute__((packed)) AlignedArrayElement {
  uint8_t pad[3];
  struct PackedElement a[1];
};
// CHECK-LABEL: define wasm_multivalue i64 @aligned_array_element(i64
__attribute__((wasm_multivalue))
struct AlignedArrayElement aligned_array_element(struct AlignedArrayElement x) { return x; }

struct __attribute__((packed)) MisalignedLaterElement {
  uint8_t pad[3];
  struct PackedElement a[2];
};
// CHECK-LABEL: define wasm_multivalue void @misaligned_later_element(ptr {{.*}}sret(%struct.MisalignedLaterElement) {{.*}}, ptr {{.*}}byval(%struct.MisalignedLaterElement)
__attribute__((wasm_multivalue))
struct MisalignedLaterElement misaligned_later_element(struct MisalignedLaterElement x) { return x; }

struct __attribute__((packed)) PackedUnionArray {
  uint8_t c;
  union Bits13 a[1];
};
// CHECK-LABEL: define wasm_multivalue i40 @packed_union_array(i40
__attribute__((wasm_multivalue))
struct PackedUnionArray packed_union_array(struct PackedUnionArray x) { return x; }

// Packing that leaves every field naturally aligned still flattens.
struct __attribute__((packed)) PackedPair { uint16_t a; uint16_t b; };
// CHECK-LABEL: define wasm_multivalue i32 @packed_pair(i32
__attribute__((wasm_multivalue))
struct PackedPair packed_pair(struct PackedPair x) { return x; }

// #pragma pack that misaligns a field fails to flatten.
#pragma pack(push, 1)
struct Pragma { uint8_t a; uint32_t b; };
#pragma pack(pop)
// CHECK-LABEL: define wasm_multivalue void @pragma_packed(ptr {{.*}}sret(%struct.Pragma) {{.*}}, ptr {{.*}}byval(%struct.Pragma)
__attribute__((wasm_multivalue))
struct Pragma pragma_packed(struct Pragma x) { return x; }

// Over-aligned members are fine as long as every field offset stays
// naturally aligned; classification depends only on the resulting layout.
struct Aligned { _Alignas(16) int a; };
// CHECK-LABEL: define wasm_multivalue i32 @aligned(i32
__attribute__((wasm_multivalue))
struct Aligned aligned(struct Aligned x) { return x; }

// Multi-member unions larger than 8 bytes fail to flatten.
union BigUnion { uint64_t a; uint8_t b[16]; };
// CHECK-LABEL: define wasm_multivalue void @big_union(ptr {{.*}}sret(%union.BigUnion) {{.*}}, ptr {{.*}}byval(%union.BigUnion)
__attribute__((wasm_multivalue))
union BigUnion big_union(union BigUnion x) { return x; }

// Multi-member unions with a floating-point member fail to flatten.
union FloatUnion { float f; uint32_t i; };
// CHECK-LABEL: define wasm_multivalue void @float_union(ptr {{.*}}sret(%union.FloatUnion) {{.*}}, ptr {{.*}}byval(%union.FloatUnion)
__attribute__((wasm_multivalue))
union FloatUnion float_union(union FloatUnion x) { return x; }

// A union with exactly one member flattens to that member's fields.
union OneFloat { float f; };
// CHECK-LABEL: define wasm_multivalue float @one_float(float
__attribute__((wasm_multivalue))
union OneFloat one_float(union OneFloat x) { return x; }

// Flexible array members fail to flatten.
struct Flexible { int a; int rest[]; };
// CHECK-LABEL: define wasm_multivalue void @flexible(ptr {{.*}}sret(%struct.Flexible) {{.*}}, ptr {{.*}}byval(%struct.Flexible)
__attribute__((wasm_multivalue))
struct Flexible flexible(struct Flexible x) { return x; }

// Zero-length arrays contribute no fields.
struct Foo13 { int empty_array[0]; };
// CHECK-LABEL: define wasm_multivalue void @f13b()
__attribute__((wasm_multivalue))
struct Foo13 f13b(struct Foo13 x) { return x; }

// Variadic arguments keep the "C" buffer convention; only the named
// arguments are flattened.
// CHECK-LABEL: define wasm_multivalue i32 @variadic(i32 {{.*}}, i32 {{.*}}, ...)
__attribute__((wasm_multivalue))
int variadic(struct Foo6 x, ...) { return x.a; }

// Test cross-calling-convention indirect calls.
typedef __attribute__((wasm_multivalue)) struct Foo6 (*mv_ptr)(struct Foo6);

// CHECK-LABEL: define void @indirect_call(
// CHECK: call wasm_multivalue {{(noundef )?}}{ i32, i32 } %{{.*}}(i32{{.*}}, i32
struct Foo6 indirect_call(mv_ptr fn, struct Foo6 x) {
  return fn(x);
}

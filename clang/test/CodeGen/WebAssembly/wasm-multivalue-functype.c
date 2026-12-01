// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +multivalue %s -S -O2 -o - | FileCheck %s

// CHECK: .functype f1 () -> ()
void f1(void) {}
// CHECK: .functype f1mv () -> ()
__attribute__((wasm_multivalue))
void f1mv(void) {}

// CHECK: .functype f2 (f32, f64) -> (i32)
int f2(float a, double b) { return (int)(a + b); }
// CHECK: .functype f2mv (f32, f64) -> (i32)
__attribute__((wasm_multivalue))
int f2mv(float a, double b) { return (int)(a + b); }

// CHECK: .functype f3 (i32, i64, i64) -> ()
__int128 f3(long double x) { return (__int128)x; }
// CHECK: .functype f3mv (i64, i64) -> (i64, i64)
__attribute__((wasm_multivalue))
__int128 f3mv(long double x) { return (__int128)x; }

struct Foo4 { };
union Bar4 { };

// CHECK: .functype f4 () -> ()
union Bar4 f4(struct Foo4 x) { union Bar4 r; return r; }
// CHECK: .functype f4mv () -> ()
__attribute__((wasm_multivalue))
union Bar4 f4mv(struct Foo4 x) { union Bar4 r; return r; }

struct Foo5 { int a; };
union Bar5 { int a; };

// CHECK: .functype f5 (i32) -> (i32)
union Bar5 f5(struct Foo5 x) { union Bar5 r; r.a = x.a; return r; }
// CHECK: .functype f5mv (i32) -> (i32)
__attribute__((wasm_multivalue))
union Bar5 f5mv(struct Foo5 x) { union Bar5 r; r.a = x.a; return r; }

struct Foo6 { int a; int b; };

// CHECK: .functype f6 (i32, i32) -> ()
struct Foo6 f6(struct Foo6 x) { return x; }
// CHECK: .functype f6mv (i32, i32) -> (i32, i32)
__attribute__((wasm_multivalue))
struct Foo6 f6mv(struct Foo6 x) { return x; }

// Integer fields are bit-packed into i32/i64 units based on their in-memory
// offsets; floating-point fields are individual values.

struct Rgba { unsigned char r, g, b, a; };

// CHECK: .functype f7 (i32, i32) -> ()
struct Rgba f7(struct Rgba x) { return x; }
// CHECK: .functype f7mv (i32) -> (i32)
__attribute__((wasm_multivalue))
struct Rgba f7mv(struct Rgba x) { return x; }

struct Mixed { unsigned short a; unsigned int b; unsigned short c; };

// CHECK: .functype f8 (i32, i32) -> ()
struct Mixed f8(struct Mixed x) { return x; }
// CHECK: .functype f8mv (i64, i32) -> (i64, i32)
__attribute__((wasm_multivalue))
struct Mixed f8mv(struct Mixed x) { return x; }

struct Entity { float scale; unsigned short id, flags; unsigned int next; };

// CHECK: .functype f9 (i32, i32) -> ()
struct Entity f9(struct Entity x) { return x; }
// CHECK: .functype f9mv (f32, i64) -> (f32, i64)
__attribute__((wasm_multivalue))
struct Entity f9mv(struct Entity x) { return x; }

// Narrow trailing integer units still produce full i32 values.
struct Three { unsigned char a, b, c; };

// CHECK: .functype f10 (i32, i32) -> ()
struct Three f10(struct Three x) { return x; }
// CHECK: .functype f10mv (i32) -> (i32)
__attribute__((wasm_multivalue))
struct Three f10mv(struct Three x) { return x; }

// Parameters needing more than 2 integer values are passed indirectly, but
// results may use up to 100 values.
struct Triple { unsigned int values[3]; };

// CHECK: .functype f11 (i32, i32) -> ()
struct Triple f11(struct Triple x) { return x; }
// CHECK: .functype f11mv (i32) -> (i32, i32, i32)
__attribute__((wasm_multivalue))
struct Triple f11mv(struct Triple x) { return x; }

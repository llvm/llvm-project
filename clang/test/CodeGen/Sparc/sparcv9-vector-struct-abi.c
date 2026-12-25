// RUN: %clang_cc1 -triple sparcv9-unknown-unknown -emit-llvm %s -o - | FileCheck %s

// Vector fields of structs are passed and returned like floating-point
// fields of the same size, as GCC does: a 4-byte vector like a float and
// each 8 bytes of a larger vector like a double.

typedef int v2i32 __attribute__((vector_size(8)));
typedef int v4i32 __attribute__((vector_size(16)));
typedef int v8i32 __attribute__((vector_size(32)));
typedef float v2f32 __attribute__((vector_size(8)));
typedef float v4f32 __attribute__((vector_size(16)));
typedef short v2i16 __attribute__((vector_size(4)));
typedef char v2i8 __attribute__((vector_size(2)));

struct s_v2i32 { v2i32 v; };
// CHECK-LABEL: define{{.*}} double @f_v2i32(double %x.coerce)
struct s_v2i32 f_v2i32(struct s_v2i32 x) { return x; }

struct s_v2f32 { v2f32 v; };
// CHECK-LABEL: define{{.*}} double @f_v2f32(double %x.coerce)
struct s_v2f32 f_v2f32(struct s_v2f32 x) { return x; }

struct s_v2i16 { v2i16 v; };
// CHECK-LABEL: define{{.*}} inreg { float, i32 } @f_v2i16(float inreg %x.coerce0, i32 inreg %x.coerce1)
struct s_v2i16 f_v2i16(struct s_v2i16 x) { return x; }

struct s_v4i32 { v4i32 v; };
// CHECK-LABEL: define{{.*}} { double, double } @f_v4i32(double %x.coerce0, double %x.coerce1)
struct s_v4i32 f_v4i32(struct s_v4i32 x) { return x; }

struct s_v4f32 { v4f32 v; };
// CHECK-LABEL: define{{.*}} { double, double } @f_v4f32(double %x.coerce0, double %x.coerce1)
struct s_v4f32 f_v4f32(struct s_v4f32 x) { return x; }

struct s_v2i32_v2i32 { v2i32 a; v2i32 b; };
// CHECK-LABEL: define{{.*}} { double, double } @f_v2i32_v2i32(double %x.coerce0, double %x.coerce1)
struct s_v2i32_v2i32 f_v2i32_v2i32(struct s_v2i32_v2i32 x) { return x; }

struct s_v2i16_v2i16 { v2i16 a; v2i16 b; };
// CHECK-LABEL: define{{.*}} inreg { float, float } @f_v2i16_v2i16(float inreg %x.coerce0, float inreg %x.coerce1)
struct s_v2i16_v2i16 f_v2i16_v2i16(struct s_v2i16_v2i16 x) { return x; }

struct s_i32_v2i32 { int i; v2i32 v; };
// CHECK-LABEL: define{{.*}} { i64, double } @f_i32_v2i32(i64 %x.coerce0, double %x.coerce1)
struct s_i32_v2i32 f_i32_v2i32(struct s_i32_v2i32 x) { return x; }

struct s_i32_v2i16 { int i; v2i16 v; };
// CHECK-LABEL: define{{.*}} inreg { i32, float } @f_i32_v2i16(i32 inreg %x.coerce0, float inreg %x.coerce1)
struct s_i32_v2i16 f_i32_v2i16(struct s_i32_v2i16 x) { return x; }

struct s_v2i32_f32 { v2i32 v; float f; };
// CHECK-LABEL: define{{.*}} inreg { double, float, i32 } @f_v2i32_f32(double inreg %x.coerce0, float inreg %x.coerce1, i32 inreg %x.coerce2)
struct s_v2i32_f32 f_v2i32_f32(struct s_v2i32_f32 x) { return x; }

struct s_nested { struct s_v2i32 s; int i; };
// CHECK-LABEL: define{{.*}} { double, i64 } @f_nested(double %x.coerce0, i64 %x.coerce1)
struct s_nested f_nested(struct s_nested x) { return x; }

// Vectors of up to 32 bytes are returned in floating-point registers.
struct s_v8i32 { v8i32 v; };
// CHECK-LABEL: define{{.*}} { double, double, double, double } @f_v8i32(ptr {{.*}}%x)
struct s_v8i32 f_v8i32(struct s_v8i32 x) { return x; }

// A vector of less than 4 bytes stays in an integer register.
struct s_v2i8 { v2i8 v; };
// CHECK-LABEL: define{{.*}} i64 @f_v2i8(i64 %x.coerce)
struct s_v2i8 f_v2i8(struct s_v2i8 x) { return x; }

// Arrays of vectors are passed in integer registers.
struct s_arr { v2i32 a[2]; };
// CHECK-LABEL: define{{.*}} { i64, i64 } @f_arr(i64 %x.coerce0, i64 %x.coerce1)
struct s_arr f_arr(struct s_arr x) { return x; }

// Vectors in unions and misaligned vectors in packed structs are passed in
// integer registers.
union u_v2i32 { v2i32 v; long l; };
// CHECK-LABEL: define{{.*}} i64 @f_union(i64 %x.coerce)
union u_v2i32 f_union(union u_v2i32 x) { return x; }

struct __attribute__((packed)) s_packed { char c; v2i32 v; };
// CHECK-LABEL: define{{.*}} { i64, i64 } @f_packed(i64 %x.coerce0, i64 %x.coerce1)
struct s_packed f_packed(struct s_packed x) { return x; }

// Variable arguments are passed in integer registers.
void variadic(int, ...);
// CHECK-LABEL: define{{.*}} void @f_vararg(
// CHECK: call void (i32, ...) @variadic(i32 noundef signext 0, i64 undef, i64 %{{.*}}, i64 %{{.*}})
void f_vararg(struct s_v4i32 x) { variadic(0, x); }

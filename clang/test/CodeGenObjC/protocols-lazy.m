// RUN: %clang_cc1 -emit-llvm -triple i686-apple-darwin8 -fobjc-runtime=macosx-fragile-10.5 -o - %s | \
// RUN:   FileCheck --implicit-check-not='OBJC_PROTOCOL_{{(INSTANCE_METHODS_)?}}P' %s

// No object generated
@protocol P0;

// No object generated
@protocol P1 -im1; @end

// Definition triggered by protocol reference.
@protocol P2 -im1; @end
void f0(void) { id x = @protocol(P2); }

// Forward definition triggered by protocol reference.
@protocol P3;
@interface UserP3<P3>
@end
@implementation UserP3
@end

// Definition triggered by class reference.
@protocol P4 -im1; @end
@interface I0<P4> @end
@implementation I0 -im1 { return 0; }; @end

// Definition following forward reference.
@protocol P5;
@interface UserP5<P5> // This generates a forward
                      // reference, which has to be
                      // updated on the next line.
@end
@protocol P5 -im1; @end
@implementation UserP5

- im1 { __builtin_unreachable(); }

@end

// Protocol reference following definition.
@protocol P6 -im1; @end
@interface I1<P6> @end
@implementation I1 -im1 { return 0; }; @end
void f3(void) { id x = @protocol(P6); }

// CHECK: @OBJC_PROTOCOL_INSTANCE_METHODS_P2 =
// CHECK: @OBJC_PROTOCOL_P2 = {{.*}}ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P2,
// CHECK: @OBJC_PROTOCOL_P3 = {{.*}}{ ptr null, ptr @OBJC_CLASS_NAME_{{.*}}, ptr null, ptr null, ptr null }
// CHECK: @OBJC_CLASS_PROTOCOLS_UserP3 = {{.*}}ptr @OBJC_PROTOCOL_P3,
// CHECK: @OBJC_PROTOCOL_INSTANCE_METHODS_P4 =
// CHECK: @OBJC_PROTOCOL_P4 = {{.*}}ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P4,
// CHECK: @OBJC_CLASS_PROTOCOLS_I0 = {{.*}}ptr @OBJC_PROTOCOL_P4,
// CHECK: @OBJC_PROTOCOL_INSTANCE_METHODS_P5 =
// CHECK: @OBJC_PROTOCOL_P5 = {{.*}}ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P5,
// CHECK: @OBJC_CLASS_PROTOCOLS_UserP5 = {{.*}}ptr @OBJC_PROTOCOL_P5,
// CHECK: @OBJC_PROTOCOL_INSTANCE_METHODS_P6 =
// CHECK: @OBJC_PROTOCOL_P6 = {{.*}}ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P6,
// CHECK: @OBJC_CLASS_PROTOCOLS_I1 = {{.*}}ptr @OBJC_PROTOCOL_P6,
// CHECK: @llvm.compiler.used =
// CHECK-SAME: ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P2,
// CHECK-SAME: ptr @OBJC_PROTOCOL_P2,
// CHECK-SAME: ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P4,
// CHECK-SAME: ptr @OBJC_PROTOCOL_P4,
// CHECK-SAME: ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P5,
// CHECK-SAME: ptr @OBJC_PROTOCOL_P5,
// CHECK-SAME: ptr @OBJC_PROTOCOL_INSTANCE_METHODS_P6,
// CHECK-SAME: ptr @OBJC_PROTOCOL_P6,
// CHECK-SAME: ptr @OBJC_PROTOCOL_P3]
// CHECK: store ptr @OBJC_PROTOCOL_P2,
// CHECK: store ptr @OBJC_PROTOCOL_P6,

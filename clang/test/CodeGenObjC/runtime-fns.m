// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,DECL %s
// RUN: %clang_cc1 -DWITHDEF -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,DEF %s

// CHECK: call ptr @objc_msgSend(i32 noundef {{.*}}12)
// DECL: declare {{.*}}ptr @objc_msgSend(i32 noundef{{.*}})
// DEF: define {{.*}}ptr @objc_msgSend(i32 noundef {{.*}}%x)
// CHECK-NOT: {{^}}de{{.*}}objc_msgSend{{[0-9]*}}(

id objc_msgSend(int x);

@interface A @end

@implementation A
-(void) f0 {
  objc_msgSend(12);
}

-(void) hello {
}
@end

void f0(id x) {
  [x hello];
}

#ifdef WITHDEF
// This isn't a very good send function.
id objc_msgSend(int x) {
  return 0;
}

void objc_assign_weak(id value, id *location) {
}

#endif

// RUN: %clang_cc1 -triple x86_64-apple-darwin10 -fobjc-runtime=macosx-fragile-10.5 -fobjc-gc -emit-llvm -o - %s | FileCheck --implicit-check-not=@objc_assign_ %s
// RUN: %clang_cc1 -x objective-c++ -triple x86_64-apple-darwin10 -fobjc-runtime=macosx-fragile-10.5 -fobjc-gc -emit-llvm -o - %s | FileCheck --implicit-check-not=@objc_assign_ %s

extern id **somefunc(void);
extern id *somefunc2(void);


// Globals

id W, *X, **Y;

void func(id a, id *b, id **c) {
   static id w, *x, **y;
   W = a;  
   w = a;
   X = b;
   x = b; 
   Y = c;
   y = c; 
}

// Instances

@interface something {
    id w, *x, **y;
}
@end

@implementation something
- (void)amethod {
    id badIdea = *somefunc2();
    w = badIdea;
    x = &badIdea;
    y = &x;
}
@end

typedef struct {
    int junk;
    id  alfred;
} AStruct;

void funct2(AStruct *aptr) {
    id **ppptr = somefunc();
    aptr->alfred = 0;
    **ppptr = aptr->alfred;
    *ppptr = somefunc2(); 
}

typedef const struct __CFString * CFStringRef;
@interface DSATextSearch {
__strong CFStringRef *_documentNames;
  struct {
    id *innerNames;
    struct {
      id *nestedDeeperNames; 
      struct I {
         id *is1;
         id is2[5];
      } arrI [3];
    } inner_most;
  } inner;

}
- filter;
@end
@implementation DSATextSearch
- filter {
  int filteredPos = 0;
  _documentNames[filteredPos] = 0; // storing into an element of array ivar. objc_assign_strongCast is needed.
  inner.innerNames[filteredPos] = 0;
  inner.inner_most.nestedDeeperNames[filteredPos] = 0;
  inner.inner_most.arrI[3].is1[5] = 0;
  inner.inner_most.arrI[3].is2[5] = 0;
  return 0;
}
@end

// CHECK-LABEL: define {{.*}}@{{.*}}func
// CHECK: call ptr @objc_assign_global(ptr %{{.*}}, ptr @W)
// CHECK: call ptr @objc_assign_global(ptr %{{.*}}, ptr @{{.*}}w)
// CHECK: call ptr @objc_assign_global(ptr %{{.*}}, ptr @X)
// CHECK: call ptr @objc_assign_global(ptr %{{.*}}, ptr @{{.*}}x)
// CHECK: call ptr @objc_assign_global(ptr %{{.*}}, ptr @Y)
// CHECK: call ptr @objc_assign_global(ptr %{{.*}}, ptr @{{.*}}y)
// CHECK: declare ptr @objc_assign_global(

// CHECK-LABEL: define {{.*}}[something amethod]"(
// CHECK: call ptr @objc_assign_ivar(
// CHECK: call ptr @objc_assign_ivar(
// CHECK: call ptr @objc_assign_ivar(
// CHECK: declare ptr @objc_assign_ivar(

// CHECK-LABEL: define {{.*}}funct2
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: declare ptr @objc_assign_strongCast(

// CHECK-LABEL: define {{.*}}[DSATextSearch filter]"(
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: call ptr @objc_assign_strongCast(
// CHECK: call ptr @objc_assign_ivar(

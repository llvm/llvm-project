// RUN: %clang_cc1 -triple i386-apple-darwin9 -fobjc-runtime=macosx-fragile-10.5 -emit-llvm -o - %s | FileCheck --implicit-check-not=".lazy_reference .objc_class_name_A" --implicit-check-not=".lazy_reference .objc_class_name_Unknown" --implicit-check-not=".lazy_reference .objc_class_name_Protocol" %s
// RUN: %clang_cc1 -triple i386-apple-darwin9 -fobjc-runtime=macosx-fragile-10.5 -DWITH_IMPL -emit-llvm -o - %s | FileCheck --check-prefix=IMPL %s

// CHECK: .lazy_reference .objc_class_name_Protocol
// CHECK: .lazy_reference .objc_class_name_A
// CHECK: .lazy_reference .objc_class_name_Unknown

// IMPL: .lazy_reference .objc_class_name_Root
// IMPL-NOT: .lazy_reference .objc_class_name_Root

@interface Root
-(id) alloc;
-(id) init;
@end

@protocol P @end

@interface A : Root
@end

@interface A (Category)
+(void) foo;
@end

#ifdef WITH_IMPL
@implementation A
@end
#endif

@interface Unknown
+test;
@end


int main(void) {
  id x = @protocol(P);
  [ A alloc ];
  [ A foo ];
  [ Unknown test ];
  return 0;
}


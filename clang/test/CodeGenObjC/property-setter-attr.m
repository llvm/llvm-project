// RUN: %clang_cc1 -emit-llvm -triple=i686-apple-darwin8 -o - %s | FileCheck %s

// CHECK: c"Ti,D,SiSetOtherThings:\00"

@interface A 
@property(setter=iSetOtherThings:) int otherThings;
@end

@implementation A
@dynamic otherThings;
@end

// RUN: %clang_cc1 -emit-llvm -o - %s -fpascal-strings | FileCheck %s

// CHECK: @Foo.s = internal global [256 x i8] c"\05Hello\00

unsigned char * Foo( void )
{
  static unsigned char s[256] = "\pHello";
  return s;
}


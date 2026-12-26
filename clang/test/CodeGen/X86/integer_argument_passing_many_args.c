// RUN: %clang_cc1 -triple x86_64-linux-gnu %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-BOTH
// RUN: %clang_cc1 -triple x86_64-linux-gnu -msmall-int-abi-compat=both %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-BOTH
// RUN: %clang_cc1 -triple x86_64-linux-gnu -msmall-int-abi-compat=clang-23 %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-CLANG
// RUN: %clang_cc1 -triple x86_64-linux-gnu -msmall-int-abi-compat=platform %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-PLATFORM
// RUN: %clang_cc1 -triple x86_64-linux-gnu -fexperimental-abi-lowering %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-BOTH
// RUN: %clang_cc1 -triple x86_64-linux-gnu -msmall-int-abi-compat=both -fexperimental-abi-lowering %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-BOTH
// RUN: %clang_cc1 -triple x86_64-linux-gnu -msmall-int-abi-compat=clang-23 -fexperimental-abi-lowering %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-CLANG
// RUN: %clang_cc1 -triple x86_64-linux-gnu -msmall-int-abi-compat=platform -fexperimental-abi-lowering %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK-PLATFORM


// CHECK-BOTH: define{{.*}} void @test(i8 noundef %x1, i8 noundef %x2, i8 noundef %x3, i8 noundef %x4, i8 noundef %x5, i8 noundef %x6, i8 noundef %x7)
// CHECK-CLANG: define{{.*}} void @test(i8 noundef signext %x1, i8 noundef signext %x2, i8 noundef signext %x3, i8 noundef signext %x4, i8 noundef signext %x5, i8 noundef signext %x6, i8 noundef signext %x7)
// CHECK-PLATFORM: define{{.*}} void @test(i8 noundef %x1, i8 noundef %x2, i8 noundef %x3, i8 noundef %x4, i8 noundef %x5, i8 noundef %x6, i8 noundef %x7)
void test(char x1, char x2, char x3, char x4, char x5, char x6, char x7) {
}

void test2(char x1, char x2, char x3, char x4, char x5, char x6, char x7) {
// CHECK-BOTH: call void @test(i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}})
// CHECK-CLANG: call void @test(i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}}, i8 noundef signext %{{.*}})
// CHECK-PLATFORM: call void @test(i8 noundef %{{.*}}, i8 noundef %{{.*}}, i8 noundef %{{.*}}, i8 noundef %{{.*}}, i8 noundef %{{.*}}, i8 noundef %{{.*}}, i8 noundef %{{.*}})
  return test(x1, x2, x3, x4, x5, x6, x7);
}

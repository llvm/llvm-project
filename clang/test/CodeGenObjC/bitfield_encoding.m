// RUN: %clang_cc1 -triple i386-unknown-unknown -fobjc-runtime=macosx-fragile-10.5 -emit-llvm -o - %s | FileCheck --check-prefix=FRAGILE %s
// RUN: %clang_cc1 -triple i386-unknown-unknown -fobjc-runtime=macosx-fragile-10.5 -fobjc-runtime=gcc -emit-llvm -o - %s | FileCheck --check-prefix=GCC %s

// FRAGILE: c"{foo=ib1b14}\00"
// FRAGILE-NOT: ib1b14

// GCC: c"{foo=ib32i1b33i14}\00"
// GCC-NOT: ib32i1b33i14

struct foo{
	int a;
	int b:1;
	int c:14;
};

const char *encoding = @encode(struct foo);

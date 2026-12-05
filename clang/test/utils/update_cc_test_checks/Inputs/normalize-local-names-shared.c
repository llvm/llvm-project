// RUN: %clang_cc1 -emit-llvm -disable-O0-optnone -o - %s | opt -passes=mem2reg -S | FileCheck %s --check-prefixes=C,LLVM
// RUN: %clang_cc1 -fclangir -emit-llvm -disable-O0-optnone -o - %s | opt -passes=mem2reg -S | FileCheck %s --check-prefixes=C,LLVM

int f(int entryv) { return entryv + 1; }

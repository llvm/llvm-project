// RUN: %clang_cc1 -std=c++20 -emit-header-unit -x c++-user-header %s -o %t.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t.pcm | FileCheck %s

inline const char *bytes() { return "\x00\x7f\x80\xb8\xff"; }
inline const char16_t *wide() { return u"\uffff"; }

// CHECK-DAG: <EXPR_STRING_LITERAL{{.*}} op[[#]]=0 op[[#]]=127 op[[#]]=128 op[[#]]=184 op[[#]]=255/>
// CHECK-DAG: <EXPR_STRING_LITERAL{{.*}} op[[#]]=255 op[[#]]=255/>

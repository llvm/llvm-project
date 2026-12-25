// RUN: %clang_cc1 -std=c++26 -freflection -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm -o - %s -verify

using info = decltype(^^int);

template <info R> void f(typename [:R:]) {} // expected-error {{cannot yet mangle dependent splice type}}

void g() { 
    f<^^int>(0); 
}

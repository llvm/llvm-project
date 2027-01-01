// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++17 -fsyntax-only -Wno-vla-cxx-extension -fsycl-is-host -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++17 -fsyntax-only -Wno-vla-cxx-extension -fsycl-is-device -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fsyntax-only -Wno-vla-cxx-extension -fsycl-is-host -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++20 -fsyntax-only -Wno-vla-cxx-extension -fsycl-is-device -verify %s

// These tests validate diagnostics for kernel parameter types.

template<typename KI, typename... Ts>
void sycl_kernel_launch(Ts&&...);

// A device copyable class type.
struct KP {};

// expected-note@+1 6{{forward declaration of 'incomplete'}}
struct incomplete;


////////////////////////////////////////////////////////////////////////////////
// Valid kernel parameter declarations.
////////////////////////////////////////////////////////////////////////////////

template<int> struct KN;

// A kernel parameter type passed by value.
[[clang::sycl_kernel_entry_point(KN<1>)]]
void ok1(KP) {}

// A kernel parameter type passed by lvalue reference.
[[clang::sycl_kernel_entry_point(KN<2>)]]
void ok2(KP&) {}

// A kernel parameter type passed by rvalue reference.
[[clang::sycl_kernel_entry_point(KN<3>)]]
void ok3(KP&&) {}

// A kernel parameter with incomplete type is permitted for an undefined kernel
// entry point function (that is not ODR-used in the TU unless the type is
// completed).
struct S4;
[[clang::sycl_external]]
[[clang::sycl_kernel_entry_point(KN<4>)]]
void ok4(S4);
struct S4 {};
void test_ok4(S4 s4) { ok4(s4); }

// A kernel parameter with reference to incomplete type is permitted for an
// undefined kernel entry point function.
struct S5;
[[clang::sycl_external]]
[[clang::sycl_kernel_entry_point(KN<5>)]]
void ok5(S5&);
void test_ok5(S5 &s5) { ok5(s5); }


////////////////////////////////////////////////////////////////////////////////
// Invalid kernel parameter declarations.
////////////////////////////////////////////////////////////////////////////////

template<int> struct BADKN;


// Kernel parameters cannot have an incomplete type if the kernel entry point
// function is defined. This includes references to incomplete type which are
// otherwise permitted for functions so long as the body of the function does
// not require the definition.

// expected-error@+2 {{variable has incomplete type 'incomplete'}}
[[clang::sycl_kernel_entry_point(BADKN<1>)]]
void bad1(incomplete) {}

// expected-error@+2 {{variable has incomplete type 'incomplete'}}
[[clang::sycl_kernel_entry_point(BADKN<2>)]]
void bad2(incomplete &) {}

// expected-error@+2 {{variable has incomplete type 'incomplete'}}
[[clang::sycl_kernel_entry_point(BADKN<3>)]]
void bad3(incomplete &&) {}

// expected-error@+2 {{variable has incomplete type 'const incomplete'}}
[[clang::sycl_kernel_entry_point(BADKN<4>)]]
void bad4(const incomplete &) {}

// expected-error@+2 {{variable has incomplete type 'incomplete'}}
[[clang::sycl_kernel_entry_point(BADKN<5>)]]
void bad5(KP, incomplete &) {}

// expected-error@+2 {{variable has incomplete type 'incomplete'}}
[[clang::sycl_kernel_entry_point(BADKN<6>)]]
void bad6(incomplete &, int = 0) {}


// Kernel parameters cannot have a reference to array type.

// expected-error@+5 {{'int (&)[2]' cannot be used as the type of a kernel parameter}}
// expected-error@+4 {{'const long (&)[2]' cannot be used as the type of a kernel parameter}}
// expected-error@+3 {{'int (&&)[2]' cannot be used as the type of a kernel parameter}}
// expected-error@+2 {{'int (&)[]' cannot be used as the type of a kernel parameter}}
[[clang::sycl_kernel_entry_point(BADKN<7>)]]
void bad7(int(&)[2], const long(&)[2], int(&&)[2], int(&)[]);

// expected-error@+5 {{'U (&)[N]' cannot be used as the type of a kernel parameter}}
// expected-error@+4 {{'int &[2]' cannot be used as the type of a kernel parameter}}
// expected-error@+3 {{'int (&)[3]' cannot be used as the type of a kernel parameter}}
template<typename KN, typename T, typename U, int N>
[[clang::sycl_kernel_entry_point(KN)]]
void bad8(T&, U(&)[N]) {}
// expected-note@+1 {{in instantiation of function template specialization 'bad8<BADKN<8>, int[2], int, 3>' requested here}}
template void bad8<BADKN<8>>(int(&)[2], int(&)[3]);


// Kernel parameters cannot have a reference to function type.

// expected-error@+2 {{'void (&)()' cannot be used as the type of a kernel parameter}}
[[clang::sycl_kernel_entry_point(BADKN<9>)]]
void bad9(void(&)());

// expected-error@+5 {{'U (&)(P)' cannot be used as the type of a kernel parameter}}
// expected-error@+4 {{'void (&)()' cannot be used as the type of a kernel parameter}}
// expected-error@+3 {{'int (&)(long)' cannot be used as the type of a kernel parameter}}
template<typename KN, typename T, typename U, typename P>
[[clang::sycl_kernel_entry_point(KN)]]
void bad10(T&, U(&)(P)) {}
// expected-note@+1 {{in instantiation of function template specialization 'bad10<BADKN<10>, void (), int, long>' requested here}}
template void bad10<BADKN<10>>(void(&)(), int(&)(long));


// Kernel parameters cannot directly or indirectly contain a data member with
// a reference type.

// expected-note@+1    3{{within field of type 'Base11' declared here}}
struct Base11 {
  // expected-error@+1 3{{'int &' cannot be used as the type of a kernel parameter}}
  int &dm;
};
// expected-note@+2    3{{within base class of type 'Base11' declared here}}
// expected-note@+1    3{{within field of type 'B11' declared here}}
struct B11 : Base11 {
  // expected-error@+1 3{{'int &' cannot be used as the type of a kernel parameter}}
  int &dm;
};
// expected-note@+4    2{{within parameter 'v' of type 'B11' declared here}}
// expected-note@+3    2{{within parameter 'lvr' of type 'B11 &' declared here}}
// expected-note@+2    2{{within parameter 'rvr' of type 'B11 &&' declared here}}
[[clang::sycl_kernel_entry_point(BADKN<11>)]]
void bad11(B11 v, B11 &lvr, B11 &&rvr) {}


// Lambda expressions passed as kernel arguments cannot capture variables by
// reference.

// expected-note-re@+3      2{{within parameter 'k' of type 'const (lambda{{.*}}) &' declared here}}
template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void bad12(const KT &k) {}
void test_bad12(int lv1, int lv2, long lv3) {
  // expected-note-re@+1     {{in instantiation of function template specialization 'bad12<BADKN<12>, (lambda{{.*}})>' requested here}}
  bad12<BADKN<12>>(
      // expected-note@+3    {{within capture 'lv1' of lambda expression here}}
      // expected-error@+2   {{'long &' cannot be used as the type of a kernel parameter}}
      // expected-note@+1    {{within capture 'lv3' of lambda expression here}}
      [&, lv2, &lv3=lv3] {
        // expected-error@+1 {{'int &' cannot be used as the type of a kernel parameter}}
        (void)lv1;
        (void)lv2;
        (void)lv3;
      });
}


// Lambda expressions passed as kernel arguments cannot capture variables by
// value that directly or indirectly contain a data member with a reference
// type.

// expected-note@+1        {{within field of type 'B13' declared here}}
struct B13 {
  // expected-error@+1     {{'int &' cannot be used as the type of a kernel parameter}}
  int &dm;
};
// expected-note-re@+3    3{{within parameter 'k' of type 'const (lambda{{.*}}) &' declared here}}
template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void bad13(const KT &k) {}
void test_bad13(B13 b13, int i) {
  // expected-error@+4     {{'B13 &' cannot be used as the type of a kernel parameter}}
  // expected-note@+3      {{within capture 'b13' of lambda expression here}}
  // expected-error@+2     {{'int &' cannot be used as the type of a kernel parameter}}
  // expected-note@+1      {{within capture 'i' of lambda expression here}}
  auto l = [&] { (void)b13; (void)i; };
  // expected-note-re@+1   {{in instantiation of function template specialization 'bad13<BADKN<13>, (lambda{{.*}})>' requested here}}
  bad13<BADKN<13>>(
      // expected-note@+2  {{within capture 'b13' of lambda expression here}}
      // expected-note@+1 2{{within capture 'l' of lambda expression here}}
      [=] {
        (void)b13;
        (void)l;
      });
}


// Lambda expressions passed as kernel arguments cannot capture arrays or VLAs
// by reference or capture a variable by value that directly or indirectly
// contains a data member with a reference to array type.

// expected-note@+1          {{within field of type 'B14' declared here}}
struct B14 {
  // expected-error@+1       {{'int (&)[2]' cannot be used as the type of a kernel parameter}}
  int (&dm)[2];
};
// expected-note-re@+3      3{{within parameter 'k' of type 'const (lambda{{.*}}) &' declared here}}
template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void bad14(const KT &k) {}
void test_bad14(B14 b14, int i) {
  int lva[2];
  int lvla[i];
  // expected-note-re@+1     {{in instantiation of function template specialization 'bad14<BADKN<14>, (lambda{{.*}})>' requested here}}
  bad14<BADKN<14>>(
      // expected-note@+3    {{within capture 'b14' of lambda expression here}}
      // expected-note@+2    {{within capture 'lva' of lambda expression here}}
      // expected-note@+1    {{within capture 'lvla' of lambda expression here}}
      [&, b14] {
        // expected-error@+1 {{'int (&)[2]' cannot be used as the type of a kernel parameter}}
        (void)lva;
        // expected-error@+1 {{'int (&)[i]' cannot be used as the type of a kernel parameter}}
        (void)lvla;
        (void)b14;
      });
}


// Lambda expressions passed as kernel arguments cannot capture arrays which
// have an element type that contains a data member with a reference type.

// expected-note@+1          {{within field of type 'B15' declared here}}
struct B15 {
  // expected-error@+1       {{'int &' cannot be used as the type of a kernel parameter}}
  int &dm;
};
// expected-note-re@+3       {{within parameter 'k' of type 'const (lambda{{.*}}) &' declared here}}
template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void bad15(const KT &k) {}
void test_bad15(int i) {
  B15 b15[2] = {i, i};
  // expected-note-re@+1     {{in instantiation of function template specialization 'bad15<BADKN<15>, (lambda{{.*}})>' requested here}}
  bad15<BADKN<15>>(
      // expected-note@+1    {{within capture 'b15' of lambda expression here}}
      [=] {
        (void)b15;
      });
}


// Kernel parameters cannot directly or indirectly contain a data member with
// a reference type declared in a dependent context.

// expected-note@+2     {{within field of type 'Base16<int &>' declared here}}
template<typename T>
struct Base16 {
  // expected-error@+1  {{'int &' cannot be used as the type of a kernel parameter}}
  T maybe_ref;
};
// expected-note@+3     {{within base class of type 'Base16<int &>' declared here}}
// expected-note@+2     {{within field of type 'B16<int>' declared here}}
template<typename T>
struct B16 : Base16<T&> {
  // expected-error@+1  {{'int &' cannot be used as the type of a kernel parameter}}
  T &ref;
};
// expected-note@+2    2{{within parameter 'b16' of type 'B16<int>' declared here}}
[[clang::sycl_kernel_entry_point(BADKN<16>)]]
void bad16(B16<int> b16) {}

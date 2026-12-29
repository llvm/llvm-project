// RUN: %clang_cc1 -triple i386-unknown-unknown -std=c17 -verify=max %s
// RUN: %clang_cc1 -triple i386-unknown-unknown -std=c17 -Werror=array-bounds -verify=maxerr %s
// RUN: %clang_cc1 -triple i386-unknown-unknown -std=c17 -Werror=array-bounds -Warray-bounds-pointer-arithmetic -verify=maxerr,arith %s
// RUN: %clang_cc1 -triple i386-unknown-unknown -x c++ -std=c++17 -Werror=array-bounds -Warray-bounds-pointer-arithmetic -verify=maxerr,arith %s

// GH136379: recovering the bounds of an address-of expression must not hide
// or duplicate the on-by-default diagnostic for an offset that cannot fit in
// the address space.
void consume(int *);

void test_object(void) {
  int x; // arith-note {{variable 'x' is declared here}}
  consume(&x + 1073741824ULL); // max-warning {{the pointer incremented by 1'073'741'824 refers past the last possible element for an array in 32-bit address space containing 32-bit (4-byte) elements (max possible 1'073'741'824 elements)}} \
                               // maxerr-error {{the pointer incremented by 1'073'741'824 refers past the last possible element for an array in 32-bit address space containing 32-bit (4-byte) elements (max possible 1'073'741'824 elements)}}
  consume(&x + 2); // arith-warning {{pointer offset 2 is outside the bounds of object 'x'}}
  consume(&x + 1);
}

void test_array(void) {
  int a[2]; // arith-note {{array 'a' declared here}}
  consume(&a[0] + 1073741824ULL); // max-warning {{the pointer incremented by 1'073'741'824 refers past the last possible element for an array in 32-bit address space containing 32-bit (4-byte) elements (max possible 1'073'741'824 elements)}} \
                                  // maxerr-error {{the pointer incremented by 1'073'741'824 refers past the last possible element for an array in 32-bit address space containing 32-bit (4-byte) elements (max possible 1'073'741'824 elements)}}
  consume(&a[0] + 3); // arith-warning {{the pointer incremented by 3 refers past the end of the array (that has type 'int[2]')}}
  consume(&a[0] + 2);
}

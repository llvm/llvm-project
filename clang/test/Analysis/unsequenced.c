// RUN: %clang_analyze_cc1 -verify %s -std=c11 -analyzer-checker=core
// RUN: %clang_analyze_cc1 -verify %s -analyzer-checker=core

#if __STDC_VERSION__ >= 201112L
#define C11
#endif

static void binary_op_checks_inline(void) {
    int a1 = 0;
    int b = 0;
    int* ip;
    int arr[10];
    
    b = a1 + (a1++);
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the read happens here}}
    // expected-note@-4{{the write happens here}}

    a1 = a1++;
    // expected-warning@-1{{multiple unsequenced modifications}}
    // expected-warning@-2{{unsequenced writes to 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the write happens here}}
    
    a1 = ++a1;
    // expected-warning@-1{{multiple unsequenced modifications}}
    // expected-warning@-2{{unsequenced writes to 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the write happens here}}
    
    a1 = a1;

    b = a1 + b + (++a1);
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the read happens here}}
    // expected-note@-4{{the write happens here}}
    
    b = (a1++) - a1;
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the read happens here}}
    
    if (a1 + (a1 = 0) == b) {}
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the read happens here}}
    // expected-note@-4{{the write happens here}}

    while (a1 + a1 == b) {}
    a1 = a1 + 1;
    a1 += a1;
    b = (a1++, a1);

    ip = &b;

    if (*ip + (a1++)) {}
    
    ip = &a1;

    if (*ip == (a1++)) {}
    // expected-warning@-1{{unsequenced write to and read from 'a1'}}
    // expected-note@-2{{the read happens here}}
    // expected-note@-3{{the write happens here}}

    *(ip + a1) = a1 -= 1;
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the read happens here}}

    // Array subscript expressions are essentially just addition

    (arr + a1)[a1++] = 0;
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the read happens here}}
    
    (arr + --a1)[a1] = 1;
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the read happens here}}

    if (((*ip = 1 || b == 2) ? 0 : 3) + a1) {}
    // expected-warning@-1{{unsequenced write to and read from 'a1'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the read happens here}}

    (arr + sizeof(a1))[1] = a1++;

    b = a1 + (long)&a1;

    b = a1 << (++a1);
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a1'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the read happens here}}

    *ip = a1 = a1 + 1;
    // expected-warning@-1{{unsequenced writes to 'a1'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}

    a1 = 2 + (a1 = 0);
    // expected-warning@-1{{unsequenced writes to 'a1'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    // expected-warning@-4{{multiple unsequenced modifications}}
    
    a1 = a1 = 1;
    // expected-warning@-1{{unsequenced writes to 'a1'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    // expected-warning@-4{{multiple unsequenced modifications}}
    
    (*&a1) = ++a1;
    // expected-warning@-1{{unsequenced writes to 'a1'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}

    (*&a1) = a1++;
    // expected-warning@-1{{unsequenced writes to 'a1'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}

    (void)a1; (void)b;
}

static void* id(void* param) {
    return param;
}

static int id_i(int param) {
    return param;
}

static void binary_op_checks_with_functions(void) {
    int a = 0;

    *(int*)id(&a) = a++; // Equivalent to a = (a++);
    // expected-warning@-1{{unsequenced writes to 'a'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}

    *(int*)id(&a) = a + 1; // Equivalent to a = a + 1;
    
    a = id_i(a++);
#ifndef C11
    // expected-warning@-2{{unsequenced writes to 'a'}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the write happens here}}
#endif
}

static void does_nothing2(int a, int b) {
}

static void function_checks_inline(void) {
    int a = 0;

    does_nothing2(a, a++);
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a'}}
    // expected-note@-3{{the read happens here}}
    // expected-note@-4{{the write happens here}}
    
    does_nothing2(a++, a++);
    // expected-warning@-1{{multiple unsequenced modifications}}
    // expected-warning@-2{{unsequenced write to and read from 'a'}}
    // expected-warning@-3{{unsequenced writes to 'a'}}
    // expected-note@-4{{the write happens here}}
    // expected-note@-5{{the read happens here}}
    // expected-note@-6{{the write happens here}}
    // expected-note@-7{{the write happens here}}

    does_nothing2(a = 0, a = 1);
    // expected-warning@-1{{unsequenced writes to 'a'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    // expected-warning@-4{{multiple unsequenced modifications}}
}

static int* inc_and_return(int* a) {
    ++*a;
    // expected-note@-1{{the write happens here}}
    return a;
}

int globalInt;

typedef int (*some_fun_t)(int);

static int some_fun_impl(int x) {
    return 0;
}

static int inc_global_int(int a) {
    globalInt++;
    return a + 1;
}

static void function_checks(void) {

    float a2 = 0.1f;
    float* fp = &a2;
    int a3 = 22;

    some_fun_t some_funs[3] = {0};

    if (inc_and_return(&globalInt) + globalInt) {}
    // expected-warning@-1{{unsequenced write to and read from 'globalInt'}}
    // expected-note@-2{{the read happens here}}
    
    if (inc_and_return(&globalInt) || globalInt) {}

    a2 = ++a2;
    // expected-warning@-1{{unsequenced writes to 'a2'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    // expected-warning@-4{{multiple unsequenced modifications}}
    
    *fp = ++*fp;
    // expected-warning@-1{{unsequenced writes to 'a2'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    
    a2 = ++*fp;
    // expected-warning@-1{{unsequenced writes to 'a2'}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}

    a3 = *inc_and_return(&a3);

    some_funs[1] = some_fun_impl;

    a3 = 1;
    some_funs[a3](a3++);
    // expected-warning@-1{{unsequenced modification and access}}
    // expected-warning@-2{{unsequenced write to and read from 'a3'}}
    // expected-note@-3{{the read happens here}}
    // expected-note@-4{{the write happens here}}
    
    if (inc_global_int(globalInt) == 0) {}

}

static void loop_checks(void) {
    char* str[3] = {0, 0, 0};

    char c = 'c';

    unsigned i;

    str[2] = &c;

    for (i = 0; i < sizeof(str) / sizeof(*str); i++) {
        if (str[i]) {
            *(str[i]) = c++;
            // expected-warning@-1{{unsequenced writes to 'c'}}
            // expected-note@-2{{the write happens here}}
            // expected-note@-3{{the write happens here}}
        }
    }
}

int globalI1;
int globalI2;

static int incGlobalI1(void) {
    return ++globalI1;
    // expected-note@-1{{the write happens here}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the read happens here}}
}

static int incGlobalI2(void) {
    return ++globalI2;
}

static int branch1(void) {
    return incGlobalI1();
}

static int branch2(void) {
    return incGlobalI2(), incGlobalI1();
}

static int branching_function_check(void) {
    return branch1() + branch2();
    // expected-warning@-1{{unsequenced write to and read from 'globalI1'}}
    // expected-warning@-2{{unsequenced writes to 'globalI1'}}
}

static int function_with_auto_lifetimes(void) {
    int a = 0;
    int b[2] = {0};
    float c = 2;

    a++;
    b[1]--;
    c = c + a;
    b[--a] = c;

    return b[0];
}

static int unsequenced_but_no_ub(void) {
    return function_with_auto_lifetimes() + function_with_auto_lifetimes();
}

static unsigned function_with_static_lifetimes(void) {
    static unsigned a = 0;
    return a++;
    // expected-note@-1{{the read happens here}}
    // expected-note@-2{{the write happens here}}
    // expected-note@-3{{the write happens here}}
    // expected-note@-4{{the write happens here}}
}

static unsigned unsequenced_with_ub(void) {
    return function_with_static_lifetimes() - function_with_static_lifetimes();
    // expected-warning@-1{{unsequenced write to and read from 'a'}}
    // expected-warning@-2{{unsequenced writes to 'a'}}
}

struct int_wrapper {
    int data;
};

int post_inc_wrapper(struct int_wrapper* wrap) {
    wrap->data += 1;
    // expected-note@-1{{the write happens here}}
    return wrap->data;
}

static void dst_tests(void) {
    struct int_wrapper wrap = {0};

    if (wrap.data + post_inc_wrapper(&wrap)) {}
    // expected-warning@-1{{unsequenced write to and read from 'wrap.data'}}
    // expected-note@-2{{the read happens here}}
}

static int same_value_assign(int* v) {
    *v = 10;
    return 1;
}

static int different_value_assign(int* m, int v) {
    return *m = v;
    // expected-note@-1{{the write happens here}}
    // expected-note@-2{{the write happens here}}
}

static int different_value_or(int* m, int v) {
    return *m |= v;
}

static int different_value_and(int* m, int v) {
    return *m &= v;
}

static int different_value_xor(int* m, int v) {
    return *m ^= v;
}

static int different_value_plus(int* m, int v) {
    return *m += v;
}

static int different_value_minus(int* m, int v) {
    return *m -= v;
}

static int different_value_mult(int* m, int v) {
    return *m *= v;
}

static int different_value_shl(int* m, int v) {
    return *m >>= v;
}

static int different_value_shr(int* m, int v) {
    return *m <<= v;
}

int same_value_assign_test(void) {
    int v = 0;
    return same_value_assign(&v) + same_value_assign(&v);
}

int different_value_compound_assign_test(void) {
    int m = 1;
    if (different_value_or(&m, 1)    + different_value_or(&m, 2)) {}
    if (different_value_and(&m, 1)   + different_value_and(&m, 2)) {}
    if (different_value_xor(&m, 1)   + different_value_xor(&m, 2)) {}
    if (different_value_plus(&m, 1)  + different_value_plus(&m, 2)) {}
    if (different_value_minus(&m, 1) + different_value_minus(&m, 2)) {}
    if (different_value_mult(&m, 1)  + different_value_mult(&m, 2)) {}
    if (different_value_shl(&m, 1)   + different_value_shl(&m, 2)) {}
    if (different_value_shr(&m, 1)   + different_value_shr(&m, 2)) {}

    if (different_value_assign(&m, 1) + different_value_assign(&m, 2)) {}
    // expected-warning@-1{{unsequenced writes to 'm'}}
    return 0;
}

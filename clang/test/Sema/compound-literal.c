// RUN: %clang_cc1 -fsyntax-only -verify=expected,ref -fblocks -pedantic %s
// RUN: %clang_cc1 -fsyntax-only -verify -fblocks -pedantic %s -fexperimental-new-constant-interpreter
// REQUIRES: LP64

struct foo { int a, b; };

static struct foo t = (struct foo){0,0};
static struct foo t1 = __builtin_choose_expr(0, (struct foo){0,0}, (struct foo){0,0});
static struct foo t2 = {0,0};
static struct foo t3 = t2; // expected-error {{initializer element is not a compile-time constant}}
static int *p = (int []){2,4};
static int x = (int){1};

static int *p2 = (int []){2,x}; // expected-error {{initializer element is not a compile-time constant}}
static long *p3 = (long []){2,"x"}; // expected-error {{incompatible pointer to integer conversion initializing 'long' with an expression of type 'char[2]'}}

typedef struct { } cache_t; // expected-warning{{empty struct is a GNU extension}}
static cache_t clo_I1_cache = ((cache_t) { } ); // expected-warning{{use of an empty initializer is a C23 extension}}

typedef struct Test {int a;int b;} Test;
static Test* ll = &(Test) {0,0};

extern void fooFunc(struct foo *pfoo);

int main(int argc, char **argv) {
 int *l = (int []){x, *p, *p2};
 fooFunc(&(struct foo){ 1, 2 });
}

struct Incomplete; // expected-note{{forward declaration of 'struct Incomplete'}}
struct Incomplete* I1 = &(struct Incomplete){1, 2, 3}; // expected-error {{variable has incomplete type}}
void IncompleteFunc(unsigned x) {
  struct Incomplete* I2 = (struct foo[x]){1, 2, 3}; // expected-error {{compound literal cannot be of variable-length array type}}
  (void){1,2,3}; // expected-error {{variable has incomplete type}}
  (void(void)) { 0 }; // expected-error{{illegal initializer type 'void (void)'}}
}

// PR6080
int array[(sizeof(int[3]) == sizeof( (int[]) {0,1,2} )) ? 1 : -1];

// Constant restriction should not apply to compound literals in blocks
int (^block)(int) = ^(int i) {
  int *array = (int[]) {i, i + 2, i + 4};
  return array[i];
};

// C99 6.5.2.5 Compound literals constraint 1: The type name shall specify an object type or an array of unknown size, but not a variable length array type.
// So check that VLA type compound literals are rejected (see https://github.com/llvm/llvm-project/issues/89835).
void vla(int n) {
  int size = 5;
  (void)(int[size]){}; // expected-warning {{use of an empty initializer is a C23 extension}}
                       // expected-error@-1 {{compound literal cannot be of variable-length array type}}
  (void)(int[size]){1}; // expected-error {{compound literal cannot be of variable-length array type}}
  (void)(int[size]){1,2,3}; // expected-error {{compound literal cannot be of variable-length array type}}
  (void)(int[size]){1,2,3,4,5}; // expected-error {{compound literal cannot be of variable-length array type}}
}

// GH87867
int foo(int *a, int b) {
    return 0;
}

int gh87867_x;
struct{int t;} a = (struct {
    __typeof__(foo(&(struct { int t; }){.t = gh87867_x}.t, 0)) t; // expected-error {{initializer element is not a compile-time constant}}
}){0};

void inside_a_func(void){
    int x;
    (void)(struct {
        __typeof__(foo(&(struct { int t; }){.t = x}.t, 0)) t;
    }){0};
}

// GH143613
#define bitcast(type, value) \
    (((union{ __typeof__(value) src; type dst; }){ (value) }).dst)


double placeholder = 10.0;
double bar = bitcast(double, placeholder);  // expected-error {{initializer element is not a compile-time constant}}

int gh143613_test(void)
{
    int foo = 4;
    foo = bitcast(int, bitcast(double, foo));
    return 0;
}

// GH25689
extern void *blah(void *arg);

const void *test2(const void *arg)
{
    return blah( ( {                      // expected-warning {{use of GNU statement expression extension}}
        union {
            __typeof__((*(const void * []) { (arg) })) _value;
            void * _cast;
        } _union;
        _union._value = ((*(const void * []) { (arg) }));
        _union._cast;
    } ) );
}

#define CAST_FROM_TO(from_type, to_type, value) \
    ( { \
        union { \
            from_type _value; \
            to_type _cast; \
        } _union = { ._value = (value) }; \
        _union._cast; \
    } )
#define CAST_TO(to_type, value) CAST_FROM_TO(__typeof__(value), to_type, value)


struct idelay {
    unsigned int value : 5;
};

void hw_write_rev_clk_idelay(struct idelay *idelay, unsigned int delay)
{
    unsigned int temp_val = CAST_TO(unsigned int,    // expected-warning {{use of GNU statement expression extension}}
         ((struct idelay) { .value = delay & 0x1F } ));
    unsigned int *temp_reg = (unsigned int *) idelay;
    *temp_reg = temp_val;
}

// GH54014: a non-const file-scope compound literal may be modified at runtime,
// so its value can't be read through a pointer in a constant initializer.
// FIXME: The bytecode interpreter still folds this read.
static int *const GH54014_p = &(int){255};
static int GH54014_x = *GH54014_p; // ref-error {{initializer element is not a compile-time constant}}
// A const-qualified compound literal can't change, so this is still folded.
static const int *const GH54014_q = &(const int){3};
static int GH54014_y = *GH54014_q;

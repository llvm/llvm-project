// RUN: %clang_cc1 -fsyntax-only -verify=volatile,mod -Wunsequenced %s
// RUN: %clang_cc1 -fsyntax-only -verify=volatile,mod -Wunsequenced -std=gnu89 %s
// RUN: %clang_cc1 -fsyntax-only -verify=volatile,mod -Wunsequenced -std=c99 %s
// RUN: %clang_cc1 -fsyntax-only -verify=volatile -Wno-unsequenced -Wunsequenced-volatile %s
// RUN: %clang_cc1 -fsyntax-only -verify=mod -Wunsequenced -Wno-unsequenced-volatile %s

volatile int v;

struct S {
  int a, b;
};

struct O {
  struct S x, y;
};

void test(void) {
  int x = 0;
  x = v + v; // volatile-warning {{unsequenced accesses to volatile qualified 'v'}}
  x = x++ + x++; // mod-warning {{multiple unsequenced modifications to 'x'}}
}

// C11 6.7.9p23: the evaluations of the initialization list expressions are
// indeterminately sequenced, not unsequenced.
void test_init_list(struct S *p) {
  int arr[2] = {v, v};
  struct S s = {.a = v, .b = v};
  *p = (struct S){.a = v, .b = v};
  struct S s2 = {v + v, 0}; // volatile-warning {{unsequenced accesses to volatile qualified 'v'}}
  int x = ((int[]){v, 0})[0] + v; // volatile-warning {{unsequenced accesses to volatile qualified 'v'}}
  struct O o = {{v}, {v}};
  struct O o2 = {{.a = v, .b = v}, {v, v}};
  struct O o3 = {{v}, {v + v}}; // volatile-warning {{unsequenced accesses to volatile qualified 'v'}}
}

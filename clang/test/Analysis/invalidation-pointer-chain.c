// RUN: %clang_analyze_cc1 -analyzer-checker=core,debug.ExprInspection \
// RUN:   -analyzer-config eagerly-assume=false -verify %s

// Invalidating a long chain of pointers must reach every pointee.
// The invalidation worklist used to remember visited clusters by the address
// of their bindings, which the store recycles while the worklist rewrites it.
// So some unvisited pointees were taken as visited and kept their old values.
// Which ones depended on the store's internal tree shape.

void clang_analyzer_eval(int);

struct Node {
  int *p;
  struct Node *next;
};

void opaque(struct Node *);

void chain(void) {
  int v0 = 0;
  int v1 = 0;
  int v2 = 0;
  int v3 = 0;
  int v4 = 0;
  int v5 = 0;
  int v6 = 0;
  int v7 = 0;
  int v8 = 0;
  int v9 = 0;
  int v10 = 0;
  int v11 = 0;
  int v12 = 0;
  int v13 = 0;
  int v14 = 0;
  int v15 = 0;
  int v16 = 0;
  int v17 = 0;
  int v18 = 0;
  int v19 = 0;
  int v20 = 0;
  int v21 = 0;
  int v22 = 0;
  int v23 = 0;
  int v24 = 0;
  int v25 = 0;
  int v26 = 0;
  int v27 = 0;
  int v28 = 0;
  int v29 = 0;
  int v30 = 0;
  int v31 = 0;
  struct Node n0;
  struct Node n1;
  struct Node n2;
  struct Node n3;
  struct Node n4;
  struct Node n5;
  struct Node n6;
  struct Node n7;
  struct Node n8;
  struct Node n9;
  struct Node n10;
  struct Node n11;
  struct Node n12;
  struct Node n13;
  struct Node n14;
  struct Node n15;
  struct Node n16;
  struct Node n17;
  struct Node n18;
  struct Node n19;
  struct Node n20;
  struct Node n21;
  struct Node n22;
  struct Node n23;
  struct Node n24;
  struct Node n25;
  struct Node n26;
  struct Node n27;
  struct Node n28;
  struct Node n29;
  struct Node n30;
  struct Node n31;
  n0.p = &v0; n0.next = &n1;
  n1.p = &v1; n1.next = &n2;
  n2.p = &v2; n2.next = &n3;
  n3.p = &v3; n3.next = &n4;
  n4.p = &v4; n4.next = &n5;
  n5.p = &v5; n5.next = &n6;
  n6.p = &v6; n6.next = &n7;
  n7.p = &v7; n7.next = &n8;
  n8.p = &v8; n8.next = &n9;
  n9.p = &v9; n9.next = &n10;
  n10.p = &v10; n10.next = &n11;
  n11.p = &v11; n11.next = &n12;
  n12.p = &v12; n12.next = &n13;
  n13.p = &v13; n13.next = &n14;
  n14.p = &v14; n14.next = &n15;
  n15.p = &v15; n15.next = &n16;
  n16.p = &v16; n16.next = &n17;
  n17.p = &v17; n17.next = &n18;
  n18.p = &v18; n18.next = &n19;
  n19.p = &v19; n19.next = &n20;
  n20.p = &v20; n20.next = &n21;
  n21.p = &v21; n21.next = &n22;
  n22.p = &v22; n22.next = &n23;
  n23.p = &v23; n23.next = &n24;
  n24.p = &v24; n24.next = &n25;
  n25.p = &v25; n25.next = &n26;
  n26.p = &v26; n26.next = &n27;
  n27.p = &v27; n27.next = &n28;
  n28.p = &v28; n28.next = &n29;
  n29.p = &v29; n29.next = &n30;
  n30.p = &v30; n30.next = &n31;
  n31.p = &v31; n31.next = 0;

  opaque(&n0);

  clang_analyzer_eval(v0 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v1 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v2 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v3 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v4 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v5 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v6 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v7 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v8 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v9 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v10 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v11 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v12 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v13 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v14 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v15 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v16 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v17 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v18 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v19 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v20 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v21 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v22 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v23 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v24 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v25 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v26 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v27 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v28 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v29 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v30 == 0); // expected-warning{{UNKNOWN}}
  clang_analyzer_eval(v31 == 0); // expected-warning{{UNKNOWN}}
}

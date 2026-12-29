// RUN: %clang_cc1 -verify -std=c11 -Wunsequenced -Wno-unused-value %s

/* WG14 N1252: Yes
 * A finer-grained specification for sequencing
 *
 * Replaces sequence points with "sequenced before", "unsequenced", and
 * "indeterminately sequenced". The paper makes no technical change, so this
 * checks that code it describes as well-defined is accepted without
 * -Wunsequenced warnings. The undefined cases need no diagnostic; warning on
 * them is a quality of implementation matter.
 */

int x, i, r, a[4];
int incx(void) { x++; return 0; }
int f(int v) { return v; }
int g(int v, int w) { return v + w; }

void well_defined(void) {
  // Examples from the paper's 6.5p2.
  i = i + 1;
  a[i] = i;
  a[a[0]] = 1;

  // A function call is indeterminately sequenced with the other evaluations
  // in the calling function, and does not interleave with them.
  r = x++ + incx();
  r = (x += 1) + incx();
  r = incx() + incx();

  // Operators that sequence their operands.
  r = i && i++;
  r = i++ || i++;
  r = i ? i++ : i--;
  r = (i++, i++);

  // Each full expression is sequenced before the next.
  i++;
  i++;
}

void undefined(void) {
  // Examples from the paper's 6.5p2.
  i = ++i + 1; // expected-warning {{multiple unsequenced modifications to 'i'}}
  a[i++] = i;  // expected-warning {{unsequenced modification and access to 'i'}}

  // Example from the paper's 5.1.2.3.
  r = (i = 1, 2 * i) + 3 * i; // expected-warning {{unsequenced modification and access to 'i'}}

  // Function arguments, and the operands of different calls, are unsequenced.
  r = g(i++, i++);      // expected-warning {{multiple unsequenced modifications to 'i'}}
  r = f(i++) + f(i++);  // expected-warning {{multiple unsequenced modifications to 'i'}}
}

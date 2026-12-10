struct S {
  int a;
  int b;
};

// Two specializations that differ only in a pointer-to-member template
// argument, used as base classes through typedefs.
template <int S::*P> struct traits {};
typedef traits<&S::a> T1;
typedef traits<&S::b> T2;

struct D : T1, T2 {
  int x = 1;
} d;

int main() {}

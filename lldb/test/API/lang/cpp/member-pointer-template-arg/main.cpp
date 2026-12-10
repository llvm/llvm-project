struct S {
  int a;
  int b;
};

// Two specializations that differ only in a pointer-to-member template
// argument.
template <int S::*P> struct traits {
  int v = 0;
};

traits<&S::a> t1;
traits<&S::b> t2;

int main() {}

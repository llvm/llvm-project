// RUN: %clang_cc1 -std=c++2c -fopenmp -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++2c -fopenmp-simd -fsyntax-only -verify %s
// expected-no-diagnostics

int g(int);
struct S { int a; long b; };

void simd_in_expansion() {
  template for (auto x : {1, 2}) {
#pragma omp simd
    for (int i = 0; i < 2; i++)
      ;
  }
}

void directives_in_expansion(int n) {
  template for (auto x : {1, 2}) {
#pragma omp parallel
    g(x);
#pragma omp parallel for
    for (int i = 0; i < x; i++)
      g(x + n);
#pragma omp for
    for (int i = 0; i < x; i++)
      g(i);
#pragma omp target
    g(x);
#pragma omp target teams distribute parallel for
    for (int i = 0; i < x; i++)
      g(x);
#pragma omp teams
    g(x);
#pragma omp task
    g(x);
#pragma omp taskloop
    for (int i = 0; i < x; i++)
      g(x);
#pragma omp sections
    {
#pragma omp section
      g(x);
    }
#pragma omp single
    g(x);
#pragma omp critical
    g(x);
    int v = 0;
#pragma omp atomic
    v += x;
#pragma omp parallel
    {
#pragma omp for
      for (int i = 0; i < x; i++)
        g(i);
#pragma omp task
      g(x);
    }
#pragma omp parallel firstprivate(n)
    g(x + n);
#pragma omp for
#pragma omp unroll partial(2)
    for (int i = 0; i < 8; i++)
      g(x + i);
#pragma omp tile sizes(2)
    for (int i = 0; i < 8; i++)
      g(x + i);
  }
}

void nested_expansion() {
  template for (auto x : {1, 2}) {
    template for (auto y : {3, 4}) {
#pragma omp parallel for
      for (int i = 0; i < x; i++)
        g(x + y);
    }
  }
}

void destructuring_expansion(S s) {
  template for (auto x : s) {
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      g(x);
  }
  template for (constexpr auto x : {1, 2}) {
#pragma omp simd
    for (int i = 0; i < x; i++)
      g(x);
    static_assert(x > 0);
  }
  constexpr int arr[] = {1, 2, 3};
  template for (auto x : arr) {
#pragma omp parallel
    g(x);
  }
}

template <typename T>
void expansion_in_template(T t) {
  T local = t;
  template for (auto x : {1, 2}) {
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      g(x + local + i);
  }
}
template void expansion_in_template<int>(int);

template <typename... Ts>
void dependent_expansion(Ts... ts) {
  template for (auto x : {ts...}) {
#pragma omp parallel
    g(x);
#pragma omp simd
    for (int i = 0; i < x; i++)
      g(x + i);
  }
}
template void dependent_expansion<int, int, int>(int, int, int);

template <typename T>
void dependent_destructuring(T t) {
  template for (auto x : t) {
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      g(x);
  }
}
template void dependent_destructuring<S>(S);

template <typename T>
struct C {
  T m;
  void mem() {
    template for (auto x : {1, 2}) {
#pragma omp parallel
      g(x + m);
    }
  }
};
template struct C<int>;

void expansion_in_lambda() {
  auto l = [] {
    template for (auto x : {1, 2}) {
#pragma omp parallel
      g(x);
    }
  };
  l();
}

void lambda_and_local_class_in_region() {
  template for (auto x : {1, 2}) {
#pragma omp parallel
    {
      struct L { int m; } l{x};
      [&] { g(l.m + x); }();
    }
  }
}

struct R { int v; };
#pragma omp declare reduction(plus : R : omp_out.v += omp_in.v) initializer(omp_priv = {0})

void declare_reduction_in_expansion() {
  template for (auto x : {1, 2}) {
#pragma omp declare reduction(mine : int : omp_out += omp_in) initializer(omp_priv = 0)
    int r = 0;
#pragma omp parallel reduction(mine : r)
    r += x;
    R rr{0};
#pragma omp parallel reduction(plus : rr)
    rr.v += x;
  }
}

void lambda_in_expansion_control() {
  template for (auto x : {1, 2}) {
    [&] { return x; }();
  }
}

void region_in_requires_expression(int n) {
  int m = n;
  static_assert(requires {
    ({
#pragma omp parallel
      g(n + m);
      7;
    });
  });
  static_assert(requires {
    ({
#pragma omp unroll partial(2)
      for (int i = 0; i < n; i++)
        g(i);
      7;
    });
  });
}

template <typename T>
void region_in_requires_expression_in_template(T t) {
  static_assert(requires {
    ({
#pragma omp parallel for
      for (int i = 0; i < 2; i++)
        g(t + i);
      7;
    });
  });
}
template void region_in_requires_expression_in_template<int>(int);

void requires_parameter_in_region() {
  static_assert(requires(int k) {
    ({
#pragma omp parallel for
#pragma omp unroll partial(2)
      for (int i = 0; i < k; i++)
        g(i);
#pragma omp parallel
      {
#pragma omp tile sizes(2)
        for (int i = 0; i < k; i++)
          g(i);
      }
      7;
    });
  });
}

#pragma omp declare reduction(cap : int : omp_out += ({ _Pragma("clang __debug captured") { omp_out++; } omp_in; }))
#pragma omp declare reduction(req : int : omp_out += requires { ({ _Pragma("clang __debug captured") { g(__func__[0]); } 7; }); } ? omp_in : 0)

void declare_reduction_with_captured_statement(int n) {
#pragma omp parallel reduction(cap : n)
  n++;
#pragma omp parallel reduction(req : n)
  n++;
}

void controls(int n) {
#pragma omp parallel
  g(n);
  [&] {
#pragma omp parallel for
    for (int i = 0; i < n; i++)
      g(i);
  }();
  struct Local {
    void f(int m) {
#pragma omp parallel
      g(m);
    }
  };
}

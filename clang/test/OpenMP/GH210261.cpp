// RUN: %clang_cc1 -verify -fopenmp -std=c++20 -fsyntax-only %s
// RUN: %clang_cc1 -verify -fopenmp-simd -std=c++20 -fsyntax-only %s
// RUN: %clang_cc1 -verify=sme -DSME -fopenmp -std=c++20 -fsyntax-only -triple aarch64-none-linux-gnu -target-feature +sme -target-feature +sme2 %s

// expected-no-diagnostics

// A lambda call operator has no type while its declarator is parsed.

template <typename... Args> void variadic(Args... args) {
  auto c = []() -> decltype(({
#pragma omp target parallel for
    for (int i = 0; i < 2; i++)
      ;
  })) {};
  c();
}

void non_template() {
  auto c = []() -> decltype(({
#pragma omp target parallel for
    for (int i = 0; i < 2; i++)
      ;
  })) {};
  c();
}

void other_positions(int n) {
  int a = 0;
  auto requires_clause = []<typename T>(T) requires(({
#pragma omp parallel
    {
    }
    true;
  })) {};
  auto generic = [](auto x) -> decltype(({
#pragma omp task
    x++;
    x;
  })) { return x; };
  auto capturing = [&]() -> decltype(({
#pragma omp teams
    {
    }
#pragma omp taskloop
    for (int i = 0; i < n; i++)
      ;
#pragma omp target
    a++;
    a;
  })) { return a; };
  generic(0);
  capturing();
}

void body() {
  auto c = []() {
#pragma omp target parallel for
    for (int i = 0; i < 2; i++)
      ;
  };
  c();
}

void instantiate() {
  variadic(1, 2.0);
}

#ifdef SME
void streaming_lambda() {
  auto c = []() __arm_streaming -> decltype(({
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      ;
  })) {
    // sme-error@+1 {{OpenMP captured regions are not yet supported in streaming functions}}
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      ;
  };
  auto za = []() __arm_inout("za") -> decltype(({
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      ;
  })) {
    // sme-error@+1 {{OpenMP captured regions are not yet supported in functions with ZA state}}
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      ;
  };
  auto zt0 = []() __arm_inout("zt0") -> decltype(({
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      ;
  })) {
    // sme-error@+1 {{OpenMP captured regions are not yet supported in functions with ZT0 state}}
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      ;
  };
}
#endif

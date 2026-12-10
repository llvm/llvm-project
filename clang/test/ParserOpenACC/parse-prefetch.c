// RUN: %clang_cc1 %s -verify -fopenacc
// RUN: %clang_cc1 %s -verify=noacc -Wno-source-uses-openacc

// noacc-no-diagnostics

int Global[10];

// expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Global[0:5])

void func(int *Ptr, int N) {
  int Array[10];
  int Sum = 0;

#pragma acc parallel loop
  for (int i = 0; i < 10; ++i) {
    // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Array[i])
    Sum += Array[i];
  }

#pragma acc parallel
  {
    // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Array[0:5], Ptr[0:N])
#pragma acc loop
    for (int i = 0; i < 5; ++i)
      Sum += Array[i] + Ptr[i];
  }

  // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch
  // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Array[0:5]
  // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch() clause list
  Sum += 1;
}

// RUN: %clang_cc1 %s -verify -fopenacc

struct S {
  int Array[10];
  // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Array[0:2])
  void member() {
    // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Array[1], this->Array[2:3])
  }
};

template <typename T>
T tmpl(T *Ptr) {
  T Sum = 0;
#pragma acc parallel loop
  for (int i = 0; i < 10; ++i) {
    // expected-warning@+1{{OpenACC 'prefetch' directive not yet implemented, pragma ignored}}
#pragma acc prefetch(Ptr[i:2])
    Sum += Ptr[i];
  }
  return Sum;
}

int use() {
  int Data[20];
  return tmpl(Data);
}

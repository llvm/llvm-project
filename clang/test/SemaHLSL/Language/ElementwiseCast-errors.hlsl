// RUN: %clang_cc1 -finclude-default-header -triple dxil-pc-shadermodel6.6-library %s -verify

export void cantCast() {
  int A[3] = {1,2,3};
  int B[4] = {1,2,3,4};
  B = (int[4])A;
  // expected-error@-1 {{C-style cast from 'int[3]' to 'int[4]' is not allowed}}
  B = __builtin_elementwise_cast(int[4], A);
  // expected-error@-1 {{invalid elementwise cast from 'int[3]' to 'int[4]'}}
}

struct R {
  int A;
  union {
    float F;
    int4 G;
  };
};

export void cantCast4() {
  int2 A = {1,2};
  R r = R(A);
  // expected-error@-1 {{functional-style cast from 'int2' (aka 'vector<int, 2>') to 'R' is not allowed}}
  R r3 = __builtin_elementwise_cast(R, A);
  // expected-error@-1 {{invalid elementwise cast from 'int2' (aka 'vector<int, 2>') to 'R'}}
  R r2;
  r2.A = 1;
  r2.F = 2.0;
  int2 B = (int2)r2;
  // expected-error@-1 {{C-style cast from 'R' to 'int2' (aka 'vector<int, 2>') is not allowed}}
  int2 C = __builtin_elementwise_cast(int2, r2);
  // expected-error@-1 {{invalid elementwise cast from 'R' to 'int2' (aka 'vector<int, 2>')}}
  int D = __builtin_elementwise_cast(int, r2);
  // expected-error@-1 {{invalid elementwise cast from 'R' to 'int'}}
}

export void nonElementwiseCasts(int Scalar, int2 Vector, float2x2 Matrix) {
  int2 Splat = __builtin_elementwise_cast(int2, Scalar);
  // expected-error@-1 {{invalid elementwise cast from 'int' to 'int2' (aka 'vector<int, 2>')}}
  int Truncated = __builtin_elementwise_cast(int, Vector);
  // expected-error@-1 {{invalid elementwise cast from 'int2' (aka 'vector<int, 2>') to 'int'}}
  float2 ConvertedVector = __builtin_elementwise_cast(float2, Vector);
  // expected-error@-1 {{invalid elementwise cast from 'int2' (aka 'vector<int, 2>') to 'float2' (aka 'vector<float, 2>')}}
  int2x2 ConvertedMatrix = __builtin_elementwise_cast(int2x2, Matrix);
  // expected-error@-1 {{invalid elementwise cast from 'float2x2' (aka 'matrix<float, 2, 2>') to 'int2x2' (aka 'matrix<int, 2, 2>')}}
}

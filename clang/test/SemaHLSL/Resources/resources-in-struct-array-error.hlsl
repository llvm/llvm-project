// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-compute -finclude-default-header -verify %s

struct A {
  RWBuffer<float> Buf;
  RWBuffer<float> ManyBufs[5];
  float f;
};

A array[10] : register(u10);

[numthreads(4,1,1)]
void main(uint GI : SV_GroupThreadID) {
  
  // expected-error@+1 {{index for struct array inside cbuffer that contains resources must be a constant integer expression}}
  array[GI].Buf[0] = 1.0f; 

  array[2].Buf[GI] = 2.0f; // ok

  // expected-error@+1 {{index for struct array inside cbuffer that contains resources must be a constant integer expression}}
  array[GI].ManyBufs[3][0] = 3.0f;

  array[1].ManyBufs[GI][0] = 4.0f; // ok

  array[1+1].ManyBufs[GI][0] = 4.0f; // ok

  int x = 3;
  array[1].ManyBufs[x][0] = 4.0f; // ok

  // dynamic indexing of local copy of struct array with resources is ok
  A localArray[10] = array;
  localArray[GI].Buf[GI] = 5.0f;

  // expected-error@+1 {{index for struct array inside cbuffer that contains resources must be a constant integer expression}}
  ((array))[GI].Buf[0] = 1.0f;

  // expected-error@+1 {{index for struct array inside cbuffer that contains resources must be a constant integer expression}}
  (((array)[GI])).ManyBufs[0][0] = 1.0f;

  // expected-error@+1 {{index for struct array inside cbuffer that contains resources must be a constant integer expression}}
  A local = ((array))[GI];

  // expected-error@+1 {{index for struct array inside cbuffer that contains resources must be a constant integer expression}}
  A unparenthesized = array[GI];

  A constant = ((array))[1];
  constant.Buf[GI] = 1.0f;

  float scalar = ((array))[GI].f;

  A localArray2[2];
  A dynamicLocal = ((localArray2))[GI];
}

// RUN: %clang_cc1 -finclude-default-header -triple dxil-pc-shadermodel6.6-library -x hlsl -fsyntax-only -verify %s

ByteAddressBuffer Buf : register(t0);
RWByteAddressBuffer RWBuf : register(u0);

// Load<T>(offset) and Store<T>(offset, value) accept array types. The overload
// with a status argument does not yet.
// TODO: DXC accepts array types here too.

uint test_load_uint_array_with_status()[4] {
  uint s1;
  return RWBuf.Load<uint[4]>(0, s1);
  // expected-error@-1 {{an array type is not allowed here}}
  // expected-note@-2 {{in instantiation of function template specialization 'hlsl::RWByteAddressBuffer::Load<unsigned int[4]>' requested here}}
}

float test_load_float_array_with_status()[2] {
  uint s1;
  return Buf.Load<float[2]>(0, s1);
  // expected-error@-1 {{an array type is not allowed here}}
  // expected-note@-2 {{in instantiation of function template specialization 'hlsl::ByteAddressBuffer::Load<float[2]>' requested here}}
}

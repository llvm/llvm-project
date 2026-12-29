// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl202x -o - -fsyntax-only %s -verify

using namespace hlsl;

/* These cases should NOT error*/

typedef float tdef[];
RWBuffer<float> globalResources[];
float global[] = {1,2,3};

/* These cases should error */

// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
tdef tdefArr;

// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
extern float externalval[];

// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
static float values[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
float globals[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
const float globals2[];

// expected-warning@+2 {{variable templates are a C++14 extension}}
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
template <typename T> T TVar[];

// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
groupshared float sharedValues[];

// Non-static struct members.
struct Data {
// expected-error@+1 {{struct/class member requires an array type with an explicit size}}
  float values[];
// expected-error@+1 {{struct/class member requires an array type with an explicit size}}
  static float things[];
};

struct Blah {
// expected-error@+1 {{struct/class member requires an array type with an explicit size}}
  RWBuffer<float> buffers[];
};

struct Holder {
// expected-error@+1 {{struct/class member requires an array type with an explicit size}}
  const float bars[];
};

// expected-error@+1 {{function parameter requires an array type with an explicit size}}
void unsizedParameter(float values[]) {}
// expected-error@+1 {{function parameter requires an array type with an explicit size}}
void multidimensionalParameter(float values[][2]) {}

// expected-error@+1 {{function parameter requires an array type with an explicit size}}
void outParameter(out float values[]) {}
// expected-error@+1 {{function parameter requires an array type with an explicit size}}
void inoutParameter(inout float values[]) {}

void examples() {

// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
  float local[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
  static float local2[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
  const float local3[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
  RWBuffer<float> localResources2[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
  const RWBuffer<float> localResources3[];
// expected-error@+1 {{definition of variable with array type needs an explicit size or an initializer}}
  static RWBuffer<float> localResources[];
}

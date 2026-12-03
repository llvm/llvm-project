// RUN: mlir-opt --mlir-disable-threading --pass-pipeline="builtin.module(convert-vector-to-spirv)" %s -o /dev/null

func.func @f(%f: vector<1 x f16>) -> i16 {
  %b = vector.bitcast %f : vector<1 x f16> to vector<1 x i16>
  vector.print %b : vector<1 x i16>
  %e = vector.extract %b[0] : i16 from vector<1 x i16>
  return %e : i16
}


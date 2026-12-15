var sideEffect = 0
var otherSideEffect = 0

// Must have a structurally different body than callee(), otherwise the two
// functions get merged and the breakpoint is hit from the wrong call.
@inline(never)
func clobberArgumentRegisters() {
  otherSideEffect = 42
}

@inline(never)
func callee() {
  sideEffect += 1 // break here
}

@inline(never)
func caller(_ optionalBytes: [UInt8]?, _ plainBytes: [UInt8]) -> Int {
  // The parameters arrive in caller-saved argument registers and are copied
  // to callee-saved registers. Depending on the LiveDebugValues
  // implementation, the debug info may only switch to the callee-saved
  // register once the argument register is clobbered by a call, i.e. after
  // the call instruction. Calling another function first ensures that the
  // location is already a callee-saved register at the call to callee(),
  // which is the PC the parent frame is looked up at.
  clobberArgumentRegisters()
  callee()
  return (optionalBytes?.count ?? 0) + plainBytes.count
}

sideEffect = caller([1, 2, 3], [4, 5, 6, 7])
sideEffect = caller(nil, [8, 9])

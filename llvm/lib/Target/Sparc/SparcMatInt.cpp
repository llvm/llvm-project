//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SparcMatInt.h"
#include "MCTargetDesc/SparcMCTargetDesc.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include <tuple>

using namespace llvm;
using namespace llvm::SparcMatInt;

// Values that need no other register: mov, sethi, sethi+or and sethi+xor.
static bool isLeaf(int64_t V) {
  return isUInt<32>(V) || (V < 0 && isInt<33>(V));
}

// Appends an instruction unless the sequence already has it, and returns its
// index.
static int append(InstSeq &Seq, const Inst &I) {
  auto *It = find_if(Seq, [&](const Inst &J) {
    return std::tie(I.Opc, I.Imm, I.Src1, I.Src2) ==
           std::tie(J.Opc, J.Imm, J.Src1, J.Src2);
  });
  int Idx = It - Seq.begin();
  if (It == Seq.end())
    Seq.push_back(I);
  return Idx;
}

static int appendLeaf(InstSeq &Seq, int64_t V) {
  if (isInt<13>(V))
    return append(Seq, {SP::ORri, V});
  if (isUInt<32>(V)) {
    int Hi = append(Seq, {SP::SETHIi, V >> 10});
    return V & 0x3ff ? append(Seq, {SP::ORri, V & 0x3ff, Hi}) : Hi;
  }
  // A negative 33-bit value is the complement of an unsigned 32-bit one: set
  // its bits 10-31 with sethi, and invert them and set bits 0-9 with xor.
  int Hi = append(Seq, {SP::SETHIi, ~V >> 10});
  return append(Seq, {SP::XORri, V | ~0x3ff, Hi});
}

static InstSeq combineHalves(int64_t V) {
  InstSeq Seq;
  int Hi = append(Seq, {SP::SLLXri, 32, appendLeaf(Seq, Hi_32(V))});
  if (Lo_32(V)) {
    int Lo = appendLeaf(Seq, Lo_32(V));
    append(Seq, {SP::ORrr, 0, Hi, Lo});
  }
  return Seq;
}

static InstSeq generate(uint64_t V, unsigned Depth) {
  InstSeq Best;
  if (isLeaf(V)) {
    appendLeaf(Best, V);
    return Best;
  }
  Best = combineHalves(V);
  if (Depth == 0)
    return Best;

  // Try forming V with one instruction from a value that is cheaper to form.
  auto Try = [&](uint64_t Sub, unsigned Opc, int64_t Imm) {
    if (Best.size() <= 2)
      return;
    InstSeq Seq = generate(Sub, Depth - 1);
    if (Seq.size() + 1 >= Best.size())
      return;
    append(Seq, {Opc, Imm, static_cast<int>(Seq.size()) - 1});
    Best = std::move(Seq);
  };
  if (unsigned TZ = llvm::countr_zero(V)) {
    Try(int64_t(V) >> TZ, SP::SLLXri, TZ);
    // Leave ten zeros for a sethi.
    if (TZ > 10)
      Try(int64_t(V) >> (TZ - 10), SP::SLLXri, TZ - 10);
  }
  // srlx discards the bits shifted out, so shift in zeros or ones.
  if (unsigned LZ = llvm::countl_zero(V)) {
    Try(V << LZ, SP::SRLXri, LZ);
    Try(V << LZ | maskTrailingOnes<uint64_t>(LZ), SP::SRLXri, LZ);
  }
  if (int64_t Lo = SignExtend64<13>(V)) {
    Try(V - Lo, SP::ADDri, Lo);
    Try(V ^ Lo, SP::XORri, Lo);
    // add can't add 4096, but sub can subtract -4096.
    if (Lo == -4096)
      Try(V - 4096, SP::SUBri, -4096);
  }
  // Invert the bits above the low ten, as sethi+xor does.
  int64_t Lox = V | ~0x3ff;
  Try(V ^ Lox, SP::XORri, Lox);
  return Best;
}

InstSeq SparcMatInt::generateInstSeq(int64_t Val) {
  // The depth is empirical: a third step takes three to four times as long and
  // shortens sequences by at most 3% on average.
  return generate(Val, 2);
}

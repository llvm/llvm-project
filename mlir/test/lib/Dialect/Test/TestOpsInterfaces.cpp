//===- TestOpsInterfaces.cpp - Test dialect ops in partition `Interfaces` -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestOpsInterfaces.h"
#include "TestFormatUtils.h"
#include "TestTypesCore.h"

using namespace mlir;
using namespace test;

#define GET_OP_CLASSES
#include "TestOpsInterfaces.cpp.inc"

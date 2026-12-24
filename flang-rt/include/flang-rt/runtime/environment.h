//===-- include/flang-rt/runtime/environment.h ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FLANG_RT_RUNTIME_ENVIRONMENT_H_
#define FLANG_RT_RUNTIME_ENVIRONMENT_H_

#include "flang/Common/optional.h"
#include "flang/Decimal/decimal.h"
#include "flang/Runtime/entry-names.h"

struct EnvironmentDefaultList;

namespace Fortran::runtime {

class Terminator;

RT_OFFLOAD_VAR_GROUP_BEGIN
#if FLANG_BIG_ENDIAN
constexpr bool isHostLittleEndian{false};
#elif FLANG_LITTLE_ENDIAN
constexpr bool isHostLittleEndian{true};
#else
#error host endianness is not known
#endif
RT_OFFLOAD_VAR_GROUP_END

// External unformatted I/O data conversions
enum class Convert { Unknown, Native, LittleEndian, BigEndian, Swap };

RT_API_ATTRS common::optional<Convert> GetConvertFromString(
    const char *, std::size_t);

struct ExecutionEnvironment {

  // List of unit(s) from environment variable FORT_CONVERT_UNIT with specific
  // conversion rules.
  struct ConvertUnit {
    Convert conversion;
    std::int32_t startUnit;
    std::int32_t endUnit;
  };

  typedef void (*ConfigEnvCallbackPtr)(
      int, const char *[], const char *[], const EnvironmentDefaultList *);

  constexpr ExecutionEnvironment() {};
  void Configure(int argc, const char *argv[], const char *envp[],
      const EnvironmentDefaultList *envDefaults);

  // Maximum number of registered pre and post ExecutionEnvironment::Configure()
  // callback functions.
  static constexpr int nConfigEnvCallback{8};

  const char *GetEnv(
      const char *name, std::size_t name_length, const Terminator &terminator);

  std::int32_t SetEnv(const char *name, std::size_t name_length,
      const char *value, std::size_t value_length,
      const Terminator &terminator);

  std::int32_t UnsetEnv(
      const char *name, std::size_t name_length, const Terminator &terminator);

  bool ParseFortConvertUnit(const char *);
  Convert UnitRtConvert(int);

  int argc{0};
  const char **argv{nullptr};
  char **envp{nullptr};

  int listDirectedOutputLineLengthLimit{79}; // FORT_FMT_RECL
  enum decimal::FortranRounding defaultOutputRoundingMode{
      decimal::FortranRounding::RoundNearest}; // RP(==PN)
  Convert conversion{Convert::Unknown}; // FORT_CONVERT
  ConvertUnit *convertUnits{nullptr}; // FORT_CONVERT_UNIT
  std::size_t numConvertUnits{0};
  bool noStopMessage{false}; // NO_STOP_MESSAGE=1 inhibits "Fortran STOP"
  // Print a stack trace for a fatal runtime error, ERROR STOP, or a fatal
  // signal. On by default, matching gfortran -fbacktrace.
  // ExecutionEnvironment::Configure() applies FLANG_ERROR_BACKTRACE=0 or 1
  // when this variable is set.
  bool backtrace{true};
  // FLANG_TIMEF_IN_MILLISECONDS=1 sets TIMEF resolution to milliseconds.
  // Default resolution is seconds.
  bool timefInMillisec{false};
  bool defaultUTF8{false}; // DEFAULT_UTF8
  bool checkPointerDeallocation{true}; // FORT_CHECK_POINTER_DEALLOCATION
  bool truncateStream{true}; // FORT_TRUNCATE_STREAM
  bool noEmptyAllocation{false}; // FORT_NO_EMPTY_ALLOCATION
  // The system environment variable FLANG_RT_COPYOUT_MODIFIED_ONLY=0
  // restores the unconditional copy-out of argument temporaries
  // (CopyOutAssign then copies every element back instead of only the
  // suffix from the first modified element through the end).
  bool copyOutModifiedOnly{true}; // FLANG_RT_COPYOUT_MODIFIED_ONLY
  // Largest payload of one subrecord of an unformatted sequential record,
  // like gfortran's -fmax-subrecord-length.  Zero selects the default of
  // 2147483639 (gfortran's default).
  std::size_t maxSubrecordLength{0}; // FLANG_RT_MAX_SUBRECORD_LENGTH

  enum InternalDebugging { WorkQueue = 1 };
  int internalDebugging{0}; // FLANG_RT_DEBUG

  // CUDA related variables
  std::size_t cudaStackLimit{0}; // ACC_OFFLOAD_STACK_SIZE
  bool cudaDeviceIsManaged{false}; // NV_CUDAFOR_DEVICE_IS_MANAGED
  bool cudaCheckError{false}; // NV_CUDAFOR_CHECK_ERROR
};

RT_OFFLOAD_VAR_GROUP_BEGIN
extern RT_VAR_ATTRS ExecutionEnvironment executionEnvironment;
RT_OFFLOAD_VAR_GROUP_END

// ExecutionEnvironment::Configure() allows for optional callback functions
// to be run pre and post the core logic.
// Most likely scenario is when a user supplied constructor function is
// run prior to _QQmain calling RTNAME(ProgramStart)().

extern "C" {
bool RTNAME(RegisterConfigureEnv)(ExecutionEnvironment::ConfigEnvCallbackPtr,
    ExecutionEnvironment::ConfigEnvCallbackPtr);
}

} // namespace Fortran::runtime
#endif // FLANG_RT_RUNTIME_ENVIRONMENT_H_

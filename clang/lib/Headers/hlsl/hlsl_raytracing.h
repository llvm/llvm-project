//===----- hlsl_raytracing.h - HLSL definitions for raytracing ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _HLSL_HLSL_RAYTRACING_H_
#define _HLSL_HLSL_RAYTRACING_H_

#include "hlsl_basic_types.h"

namespace hlsl {

// RayDesc, RaytracingAccelerationStructure and RayQuery are builtin types
// declared by the compiler.

// Corresponds to dxil::RayFlag.
typedef uint RAY_FLAG;
static const uint RAY_FLAG_NONE = 0x00;
static const uint RAY_FLAG_FORCE_OPAQUE = 0x01;
static const uint RAY_FLAG_FORCE_NON_OPAQUE = 0x02;
static const uint RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH = 0x04;
static const uint RAY_FLAG_SKIP_CLOSEST_HIT_SHADER = 0x08;
static const uint RAY_FLAG_CULL_BACK_FACING_TRIANGLES = 0x10;
static const uint RAY_FLAG_CULL_FRONT_FACING_TRIANGLES = 0x20;
static const uint RAY_FLAG_CULL_OPAQUE = 0x40;
static const uint RAY_FLAG_CULL_NON_OPAQUE = 0x80;
static const uint RAY_FLAG_SKIP_TRIANGLES = 0x100;
static const uint RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES = 0x200;
_HLSL_AVAILABILITY(shadermodel, 6.9)
static const uint RAY_FLAG_FORCE_OMM_2_STATE = 0x400;

// Corresponds to dxil::RayQueryFlag.
typedef uint RAYQUERY_FLAG;
static const uint RAYQUERY_FLAG_NONE = 0;
_HLSL_AVAILABILITY(shadermodel, 6.9)
static const uint RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS = 1;
_HLSL_AVAILABILITY(shadermodel, 6.10)
static const uint RAYQUERY_FLAG_ALLOW_CLUSTERED_GEOMETRY = 2;

// Corresponds to dxil::CommittedStatus.
typedef uint COMMITTED_STATUS;
static const uint COMMITTED_NOTHING = 0;
static const uint COMMITTED_TRIANGLE_HIT = 1;
static const uint COMMITTED_PROCEDURAL_PRIMITIVE_HIT = 2;

// Corresponds to dxil::CandidateType.
typedef uint CANDIDATE_TYPE;
static const uint CANDIDATE_NON_OPAQUE_TRIANGLE = 0;
static const uint CANDIDATE_PROCEDURAL_PRIMITIVE = 1;

// Corresponds to dxil::HitKind.
static const uint HIT_KIND_NONE = 0x00;
static const uint HIT_KIND_TRIANGLE_FRONT_FACE = 0xFE;
static const uint HIT_KIND_TRIANGLE_BACK_FACE = 0xFF;

} // namespace hlsl

#endif //_HLSL_HLSL_RAYTRACING_H_

//===--- wchar.h - Stub header for tests ------------------------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//


#ifndef _WCHAR_H_
#define _WCHAR_H_

#ifndef __cplusplus
typedef __WCHAR_TYPE__ wchar_t;
#endif

typedef __builtin_va_list va_list;
typedef struct _FILE FILE;

int vwscanf( const wchar_t* format, va_list vlist );
int vfwscanf( FILE* stream, const wchar_t* format, va_list vlist );
int vswscanf( const wchar_t* buffer, const wchar_t* format, va_list vlist );
int swscanf (const wchar_t* ws, const wchar_t* format, ...);
int wscanf( const wchar_t *format, ... );
int fwscanf( FILE *stream, const wchar_t *format, ... );

#ifdef __cplusplus
namespace std {
  using ::vwscanf;
  using ::vfwscanf;
  using ::vswscanf;
  using ::swscanf;
  using ::wscanf;
  using ::fwscanf;
}
#endif

#endif
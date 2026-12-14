//===--- stdio.h - Stub header for tests ------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _STDIO_H_
#define _STDIO_H_

#ifdef __cplusplus
#define restrict /*restrict*/
#endif

// A header intended to contain C standard input and output library
// declarations.

typedef struct _FILE FILE;
FILE *stdin;
FILE *stdout;
FILE *stderr;
typedef __typeof(sizeof(int)) size_t;
typedef __builtin_va_list va_list;
#define NULL (0)

int fscanf ( FILE *restrict stream, const char *restrict format, ... );
int scanf ( const char *restrict format, ... );
int sscanf ( const char *restrict s, const char *restrict format, ...);
int vscanf( const char *restrict format, va_list vlist );
int vfscanf ( FILE *restrict stream, const char *restrict format,
    va_list arg );
int vsscanf( const char *restrict buffer, const char *restrict format,
    va_list vlist );

int printf( const char* format, ... );
int sprintf( char* buffer, const char* format, ... );
int vsprintf (char * s, const char * format, va_list arg );
int vsnprintf (char * s, size_t n, const char * format, va_list arg );
int fprintf( FILE* stream, const char* format, ... );
int snprintf( char* restrict buffer, size_t bufsz,
              const char* restrict format, ... );

#ifdef __cplusplus
namespace std {
  using ::fscanf;
  using ::scanf;
  using ::sscanf;
  using ::vscanf;
  using ::vfscanf;
  using ::vsscanf;

  using ::printf;
  using ::sprintf;
  using ::vsprintf;
  using ::vsnprintf;
  using ::fprintf;
  using ::snprintf;
 } // namespace std
 #endif

#endif // _STDIO_H_

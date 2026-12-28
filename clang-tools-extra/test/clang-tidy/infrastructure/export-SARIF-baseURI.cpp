// RUN: rm -rf %t && mkdir -p %t/real/src/testing && ln -s %t/real %t/project
// RUN: grep -Ev "// *[A-Z-]+:" %s > %t/project/src/testing/export-SARIF-baseURI-input.cpp
// RUN: not clang-tidy %t/project/src/testing/export-SARIF-baseURI-input.cpp \
// RUN:   -checks="-*,google-explicit-constructor,clang-diagnostic-missing-prototypes,clang-diagnostic-zero-length-array" \
// RUN:   --warnings-as-errors="clang-diagnostic-missing-prototypes,google-explicit-constructor" \
// RUN:   -experimental-sarif-export=%t.sarif \
// RUN:   -experimental-sarif-base-uri=PROJROOT=%t/././project \
// RUN:   -experimental-sarif-base-uri=SRCROOT=%t/project/src/../src/../src \
// RUN:   -experimental-sarif-base-uri=TESTDIR=file://%if system-windows %{/%}%/t/project/src/testing \
// RUN:   -experimental-sarif-base-uri=%EXAMPLE%=%t/example/ \
// RUN:   -- -Wmissing-prototypes -Wzero-length-array > %t.msg 2>&1
// RUN: FileCheck -input-file=%t.msg -check-prefix=CHECK-MESSAGES %s -implicit-check-not='{{warning|error|note}}:'
// RUN: FileCheck -input-file=%t.sarif -check-prefix=CHECK-SARIF %s
#define X(n) void n ## n() {}
X(f)
int a[-1];
int b[0];

void test(x);
struct Foo {
  member;
  Foo(int) {}
};

//CHECK-MESSAGES: -input.cpp:2:1: error: no previous prototype for function 'ff' [clang-diagnostic-missing-prototypes,-warnings-as-errors]
//CHECK-MESSAGES: -input.cpp:1:19: note: expanded from macro 'X'
//CHECK-MESSAGES: {{^}}note: expanded from here{{$}}
//CHECK-MESSAGES: -input.cpp:2:1: note: declare 'static' if the function is not intended to be used outside of this translation unit
//CHECK-MESSAGES: -input.cpp:1:14: note: expanded from macro 'X'
//CHECK-MESSAGES: -input.cpp:3:7: error: 'a' declared as an array with a negative size [clang-diagnostic-error]
//CHECK-MESSAGES: -input.cpp:4:7: warning: zero size arrays are an extension [clang-diagnostic-zero-length-array]
//CHECK-MESSAGES: -input.cpp:6:11: error: unknown type name 'x' [clang-diagnostic-error]
//CHECK-MESSAGES: -input.cpp:8:3: error: a type specifier is required for all declarations [clang-diagnostic-error]
//CHECK-MESSAGES: -input.cpp:9:3: error: single-argument constructors must be marked explicit to avoid unintentional implicit conversions [google-explicit-constructor,-warnings-as-errors]

//CHECK-SARIF: {
//CHECK-SARIF-NEXT:   "$schema": "https://docs.oasis-open.org/sarif/sarif/v2.1.0/cos02/schemas/sarif-schema-2.1.0.json",
//CHECK-SARIF-NEXT:   "runs": [
//CHECK-SARIF-NEXT:     {
//CHECK-SARIF-NEXT:       "artifacts": [
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "length": {{[0-9]+}},
//CHECK-SARIF-NEXT:           "location": {
//CHECK-SARIF-NEXT:             "index": 0,
//CHECK-SARIF-NEXT:             "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:             "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "mimeType": "text/plain",
//CHECK-SARIF-NEXT:           "roles": [
//CHECK-SARIF-NEXT:             "resultFile"
//CHECK-SARIF-NEXT:           ]
//CHECK-SARIF-NEXT:         }
//CHECK-SARIF-NEXT:       ],
//CHECK-SARIF-NEXT:       "columnKind": "unicodeCodePoints",
//CHECK-SARIF-NEXT:       "originalUriBaseIds": {
//CHECK-SARIF-NEXT:         "%EXAMPLE%": {
//CHECK-SARIF-NEXT:           "uri": "file:///{{.*}}/example/"
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         "PROJROOT": {
//CHECK-SARIF-NEXT:           "uri": "file:///{{.*}}/project/"
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         "SRCROOT": {
//CHECK-SARIF-NEXT:           "uri": "src/",
//CHECK-SARIF-NEXT:           "uriBaseId": "PROJROOT"
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         "TESTDIR": {
//CHECK-SARIF-NEXT:           "uri": "testing/",
//CHECK-SARIF-NEXT:           "uriBaseId": "SRCROOT"
//CHECK-SARIF-NEXT:         }
//CHECK-SARIF-NEXT:       },
//CHECK-SARIF-NEXT:       "results": [
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "level": "error",
//CHECK-SARIF-NEXT:           "locations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 2,
//CHECK-SARIF-NEXT:                   "endLine": 2,
//CHECK-SARIF-NEXT:                   "startColumn": 1,
//CHECK-SARIF-NEXT:                   "startLine": 2
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "message": {
//CHECK-SARIF-NEXT:             "text": "no previous prototype for function 'ff'"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "relatedLocations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "id": 0,
//CHECK-SARIF-NEXT:               "message": {
//CHECK-SARIF-NEXT:                 "text": "expanded from macro 'X'"
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 20,
//CHECK-SARIF-NEXT:                   "endLine": 1,
//CHECK-SARIF-NEXT:                   "startColumn": 19,
//CHECK-SARIF-NEXT:                   "startLine": 1
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             },
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "id": 1,
//CHECK-SARIF-NEXT:               "message": {
//CHECK-SARIF-NEXT:                 "text": "expanded from here"
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             },
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "id": 2,
//CHECK-SARIF-NEXT:               "message": {
//CHECK-SARIF-NEXT:                 "text": "declare 'static' if the function is not intended to be used outside of this translation unit"
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 2,
//CHECK-SARIF-NEXT:                   "endLine": 2,
//CHECK-SARIF-NEXT:                   "startColumn": 1,
//CHECK-SARIF-NEXT:                   "startLine": 2
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             },
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "id": 3,
//CHECK-SARIF-NEXT:               "message": {
//CHECK-SARIF-NEXT:                 "text": "expanded from macro 'X'"
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 15,
//CHECK-SARIF-NEXT:                   "endLine": 1,
//CHECK-SARIF-NEXT:                   "startColumn": 14,
//CHECK-SARIF-NEXT:                   "startLine": 1
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "ruleId": "clang-diagnostic-missing-prototypes",
//CHECK-SARIF-NEXT:           "ruleIndex": 0
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "level": "error",
//CHECK-SARIF-NEXT:           "locations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 8,
//CHECK-SARIF-NEXT:                   "endLine": 3,
//CHECK-SARIF-NEXT:                   "startColumn": 7,
//CHECK-SARIF-NEXT:                   "startLine": 3
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "message": {
//CHECK-SARIF-NEXT:             "text": "'a' declared as an array with a negative size"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "ruleId": "clang-diagnostic-error",
//CHECK-SARIF-NEXT:           "ruleIndex": 1
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "level": "warning",
//CHECK-SARIF-NEXT:           "locations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 8,
//CHECK-SARIF-NEXT:                   "endLine": 4,
//CHECK-SARIF-NEXT:                   "startColumn": 7,
//CHECK-SARIF-NEXT:                   "startLine": 4
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "message": {
//CHECK-SARIF-NEXT:             "text": "zero size arrays are an extension"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "ruleId": "clang-diagnostic-zero-length-array",
//CHECK-SARIF-NEXT:           "ruleIndex": 2
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "level": "error",
//CHECK-SARIF-NEXT:           "locations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 12,
//CHECK-SARIF-NEXT:                   "endLine": 6,
//CHECK-SARIF-NEXT:                   "startColumn": 11,
//CHECK-SARIF-NEXT:                   "startLine": 6
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "message": {
//CHECK-SARIF-NEXT:             "text": "unknown type name 'x'"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "ruleId": "clang-diagnostic-error",
//CHECK-SARIF-NEXT:           "ruleIndex": 1
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "level": "error",
//CHECK-SARIF-NEXT:           "locations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 4,
//CHECK-SARIF-NEXT:                   "endLine": 8,
//CHECK-SARIF-NEXT:                   "startColumn": 3,
//CHECK-SARIF-NEXT:                   "startLine": 8
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "message": {
//CHECK-SARIF-NEXT:             "text": "a type specifier is required for all declarations"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "ruleId": "clang-diagnostic-error",
//CHECK-SARIF-NEXT:           "ruleIndex": 1
//CHECK-SARIF-NEXT:         },
//CHECK-SARIF-NEXT:         {
//CHECK-SARIF-NEXT:           "level": "error",
//CHECK-SARIF-NEXT:           "locations": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "physicalLocation": {
//CHECK-SARIF-NEXT:                 "artifactLocation": {
//CHECK-SARIF-NEXT:                   "index": 0,
//CHECK-SARIF-NEXT:                   "uri": "export-SARIF-baseURI-input.cpp",
//CHECK-SARIF-NEXT:                   "uriBaseId": "TESTDIR"
//CHECK-SARIF-NEXT:                 },
//CHECK-SARIF-NEXT:                 "region": {
//CHECK-SARIF-NEXT:                   "endColumn": 4,
//CHECK-SARIF-NEXT:                   "endLine": 9,
//CHECK-SARIF-NEXT:                   "startColumn": 3,
//CHECK-SARIF-NEXT:                   "startLine": 9
//CHECK-SARIF-NEXT:                 }
//CHECK-SARIF-NEXT:               }
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "message": {
//CHECK-SARIF-NEXT:             "text": "single-argument constructors must be marked explicit to avoid unintentional implicit conversions"
//CHECK-SARIF-NEXT:           },
//CHECK-SARIF-NEXT:           "ruleId": "google-explicit-constructor",
//CHECK-SARIF-NEXT:           "ruleIndex": 3
//CHECK-SARIF-NEXT:         }
//CHECK-SARIF-NEXT:       ],
//CHECK-SARIF-NEXT:       "tool": {
//CHECK-SARIF-NEXT:         "driver": {
//CHECK-SARIF-NEXT:           "fullName": "clang-tidy",
//CHECK-SARIF-NEXT:           "informationUri": "https://clang.llvm.org/extra/clang-tidy/",
//CHECK-SARIF-NEXT:           "language": "en-US",
//CHECK-SARIF-NEXT:           "name": "clang-tidy",
//CHECK-SARIF-NEXT:           "rules": [
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "defaultConfiguration": {
//CHECK-SARIF-NEXT:                 "enabled": true,
//CHECK-SARIF-NEXT:                 "level": "error",
//CHECK-SARIF-NEXT:                 "rank": 50
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "fullDescription": {
//CHECK-SARIF-NEXT:                 "text": ""
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "id": "clang-diagnostic-missing-prototypes",
//CHECK-SARIF-NEXT:               "name": "clang-diagnostic-missing-prototypes"
//CHECK-SARIF-NEXT:             },
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "defaultConfiguration": {
//CHECK-SARIF-NEXT:                 "enabled": true,
//CHECK-SARIF-NEXT:                 "level": "error",
//CHECK-SARIF-NEXT:                 "rank": 50
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "fullDescription": {
//CHECK-SARIF-NEXT:                 "text": ""
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "id": "clang-diagnostic-error",
//CHECK-SARIF-NEXT:               "name": "clang-diagnostic-error"
//CHECK-SARIF-NEXT:             },
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "defaultConfiguration": {
//CHECK-SARIF-NEXT:                 "enabled": true,
//CHECK-SARIF-NEXT:                 "level": "warning",
//CHECK-SARIF-NEXT:                 "rank": -1
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "fullDescription": {
//CHECK-SARIF-NEXT:                 "text": ""
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "id": "clang-diagnostic-zero-length-array",
//CHECK-SARIF-NEXT:               "name": "clang-diagnostic-zero-length-array"
//CHECK-SARIF-NEXT:             },
//CHECK-SARIF-NEXT:             {
//CHECK-SARIF-NEXT:               "defaultConfiguration": {
//CHECK-SARIF-NEXT:                 "enabled": true,
//CHECK-SARIF-NEXT:                 "level": "error",
//CHECK-SARIF-NEXT:                 "rank": 50
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "fullDescription": {
//CHECK-SARIF-NEXT:                 "text": ""
//CHECK-SARIF-NEXT:               },
//CHECK-SARIF-NEXT:               "id": "google-explicit-constructor",
//CHECK-SARIF-NEXT:               "name": "google-explicit-constructor"
//CHECK-SARIF-NEXT:             }
//CHECK-SARIF-NEXT:           ],
//CHECK-SARIF-NEXT:           "version": "{{.*}}"
//CHECK-SARIF-NEXT:         }
//CHECK-SARIF-NEXT:       }
//CHECK-SARIF-NEXT:     }
//CHECK-SARIF-NEXT:   ],
//CHECK-SARIF-NEXT:   "version": "{{.*}}"
//CHECK-SARIF-NEXT: }

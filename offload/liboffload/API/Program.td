//===-- Program.td - Program definitions for Offload -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains Offload API definitions related to the program handle
//
//===----------------------------------------------------------------------===//

def olCreateProgram : Function {
    let desc = "Create a program for a device from a binary image.";
    let details = [
        "`olCreateProgram` loads the binary image described by `ProgData` and "
        "`ProgDataSize` onto `Device` and stores the handle of the resulting "
        "program in `Program`.",
        "The program belongs to the context passed as `Context`.",
        "`Device` must be one of the devices of `Context`.",
        "The program can only be used with resources (queues, memory "
        "allocations) created in `Context`.",
        "`ProgData` is copied. It need not remain valid after the call returns. "
        "The binary image must be compatible with `Device`, as reported by "
        "`olIsValidBinary`.",
        "The caller owns the returned program and must release it with a "
        "subsequent call to `olDestroyProgram`. The same binary image may be "
        "used to create any number of programs. Each program is independent of "
        "the others.",
        "`Context` must remain valid for the lifetime of the program.",
        "If `olCreateProgram` fails, `Program` is not written.",
        "`olCreateProgram` is thread safe."
    ];
    let params = [
        Param<"ol_context_handle_t", "Context", "context the program belongs to", PARAM_IN>,
        Param<"ol_device_handle_t", "Device", "device the program is loaded onto", PARAM_IN>,
        Param<"const void*", "ProgData", "binary image of the program", PARAM_IN>,
        Param<"size_t", "ProgDataSize", "size of the binary image in bytes", PARAM_IN>,
        Param<"ol_program_handle_t*", "Program", "receives the handle of the created program", PARAM_OUT>
    ];
    let returns = [
        Return<"OL_ERRC_INVALID_BINARY", [
            "`ProgData` and `ProgDataSize` do not describe a binary image that is compatible with `Device`, or `ProgDataSize` is zero"
        ]>,
        Return<"OL_ERRC_INVALID_DEVICE", [
            "`Device` does not belong to `Context`"
        ]>
    ];
}

def olIsValidBinary : Function {
    let desc = "Check whether a binary image is compatible with a device.";
    let details = [
        "`olIsValidBinary` stores in `Valid` whether the binary image described "
        "by `ProgData` and `ProgDataSize` can be loaded onto `Device`.",
        "An image that is incompatible with `Device`, empty or malformed is "
        "reported by setting `Valid` to false. The call still succeeds.",
        "`olIsValidBinary` does not load the image onto `Device`.",
        "`olIterateCompatibleDevices` reports every device for which "
        "`olIsValidBinary` sets `Valid` to true for the same image.",
        "`olIsValidBinary` is thread safe."
    ];
    let params = [
        Param<"ol_device_handle_t", "Device", "device to check the binary image against", PARAM_IN>,
        Param<"const void*", "ProgData", "binary image to check", PARAM_IN>,
        Param<"size_t", "ProgDataSize", "size of the binary image in bytes", PARAM_IN>,
        Param<"bool*", "Valid", "receives true if the image is compatible with `Device`", PARAM_OUT>
    ];
    let returns = [];
}

def olIterateCompatibleDevices : Function {
    let desc = "Iterate over the devices that are compatible with a binary image.";
    let details = [
        "`olIterateCompatibleDevices` calls `Callback` once for each device that "
        "can load the binary image described by `ProgData` and `ProgDataSize`.",
        "These are the devices for which `olIsValidBinary` sets `Valid` to true "
        "for the same image.",
        "`UserData` is passed to every call of `Callback` unchanged. It may be "
        "NULL.",
        "If `Callback` returns false, the iteration stops.",
        "`olIterateCompatibleDevices` does not load the image onto any device. "
        "An empty image is compatible with no device, so `Callback` is not "
        "called.",
        "`olIterateCompatibleDevices` is thread safe."
    ];
    let params = [
        Param<"const void*", "ProgData", "binary image to check", PARAM_IN>,
        Param<"size_t", "ProgDataSize", "size of the binary image in bytes", PARAM_IN>,
        Param<"ol_device_iterate_cb_t", "Callback", "function called for each compatible device", PARAM_IN>,
        Param<"void*", "UserData", "passed to `Callback` unchanged", PARAM_IN_OPTIONAL>
    ];
    let returns = [];
}

def olDestroyProgram : Function {
    let desc = "Destroy a program.";
    let details = [
        "`olDestroyProgram` releases `Program`. After a successful call the "
        "handle is invalid and must not be used.",
        "Symbols obtained from `Program` become invalid with it.",
        "`olDestroyProgram` does not wait for work that uses `Program`. The "
        "caller must ensure that such work has completed.",
        "If `olDestroyProgram` fails, `Program` is left in an undefined state "
        "and must not be used, including in another call to `olDestroyProgram`.",
        "May be called concurrently with calls that operate on other programs. "
        "The caller must ensure that no other thread uses `Program` during or "
        "after the call."
    ];
    let params = [
        Param<"ol_program_handle_t", "Program", "program to destroy", PARAM_IN>
    ];
    let returns = [];
}

def ol_program_info_t : Enum {
  let desc = "Supported program info.";
  let is_typed = 1;
  let etors = [
    TaggedEtor<"IMAGE_BASE", "const void *", "The start of the image of the program. For IR inputs that were compiled by the platform this is the compiled image. It is owned by the program and valid only while the program exists.">,
    TaggedEtor<"IMAGE_SIZE", "size_t", "The size in bytes of the image described by `OL_PROGRAM_INFO_IMAGE_BASE`.">,
  ];
}

def olGetProgramInfo : Function {
  let desc = "Query a property of a program.";
  let details = [
    "`olGetProgramInfo` writes the value of the property `PropName` of "
    "`Program` to `PropValue`.",
    "`PropSize` is the size in bytes of the storage pointed to by "
    "`PropValue`. It must be at least the number of bytes that "
    "`olGetProgramInfo` needs to store the value of `PropName`, which "
    "`olGetProgramInfoSize` reports. A larger `PropSize` is accepted.",
    "`ol_program_info_t` describes each property.",
    "A pointer returned for `OL_PROGRAM_INFO_IMAGE_BASE` is owned by `Program`. "
    "The caller must not release it, and it is valid only while `Program` "
    "exists.",
    "`olGetProgramInfo` is thread safe."
  ];
  let params = [
    Param<"ol_program_handle_t", "Program", "program to query", PARAM_IN>,
    Param<"ol_program_info_t", "PropName", "property to retrieve", PARAM_IN>,
    Param<"size_t", "PropSize", "size in bytes of the storage pointed to by `PropValue`", PARAM_IN>,
    TypeTaggedParam<"void*", "PropValue", "receives the property value", PARAM_OUT,
      TypeInfo<"PropName" , "PropSize">>
  ];
  let returns = [
    Return<"OL_ERRC_INVALID_SIZE", [
      "`PropSize == 0`",
      "`PropSize` is smaller than the size of the result"
    ]>,
    Return<"OL_ERRC_INVALID_ENUMERATION", [
      "`PropName` is not a valid `ol_program_info_t` value"
    ]>
  ];
}

def olGetProgramInfoSize : Function {
  let desc = "Query the storage size of a program property.";
  let details = [
    "`olGetProgramInfoSize` writes to `PropSizeRet` the number of bytes that "
    "`olGetProgramInfo` needs to return the property `PropName` of "
    "`Program`.",
    "`olGetProgramInfoSize` is thread safe."
  ];
  let params = [
    Param<"ol_program_handle_t", "Program", "program to query", PARAM_IN>,
    Param<"ol_program_info_t", "PropName", "property to query", PARAM_IN>,
    Param<"size_t*", "PropSizeRet", "receives the required size in bytes", PARAM_OUT>
  ];
  let returns = [
    Return<"OL_ERRC_INVALID_ENUMERATION", [
      "`PropName` is not a valid `ol_program_info_t` value"
    ]>
  ];
}

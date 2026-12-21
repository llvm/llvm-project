//===-- Event.td - Event definitions for Offload -----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains Offload API definitions related to the event handle
//
//===----------------------------------------------------------------------===//

def ol_event_flags_t : Enum {
  let desc = "Event creation flags.";
  let etors = [
    Etor<"NONE", "The event is used only for synchronization.">,
    Etor<"ENABLE_PROFILING", "Request that the backend collect timing data for "
      "use with `olGetEventElapsedTime`. Timing data is available only where "
      "the backend supports it.">
  ];
}

def olCreateEvent : Function {
    let desc = "Create an event that tracks the work submitted to a queue.";
    let details = [
      "`olCreateEvent` creates an event on `Queue` and stores its handle in "
      "`Event`.",
      "The event is complete once all work submitted to `Queue` before the "
      "`olCreateEvent` call has completed. An event created on a queue with "
      "no pending work is complete.",
      "The created event can be customized with `Flags`, see "
      "`ol_event_flags_t`.",
      "The caller owns the returned event and must release it with a "
      "subsequent call to `olDestroyEvent`.",
      "The event remains valid after `Queue` is destroyed and can still be "
      "passed to `olSyncEvent`, `olWaitEvents` and `olDestroyEvent`. If the "
      "context of `Queue` is destroyed first, the event is left in an "
      "undefined state and must not be used.",
      "`olCreateEvent` is thread safe."
    ];
    let params = [
        Param<"ol_queue_handle_t", "Queue", "queue the event is created on", PARAM_IN>,
        Param<"ol_event_flags_t", "Flags", "event creation flags", PARAM_IN>,
        Param<"ol_event_handle_t*", "Event", "receives the handle of the created event", PARAM_OUT>
    ];
    let returns = [];
}

def olDestroyEvent : Function {
    let desc = "Destroy an event.";
    let details = [
      "`olDestroyEvent` releases `Event`. After a successful call the handle "
      "is invalid and must not be used.",
      "The work tracked by `Event` is not cancelled and runs to completion. "
      "`olDestroyEvent` does not wait for it.",
      "If `olDestroyEvent` fails, `Event` is not released. It is left in an "
      "undefined state and must not be used, including in another call to "
      "`olDestroyEvent`.",
      "May be called concurrently with calls that operate on other events. "
      "The caller must ensure that no other thread uses `Event` during or "
      "after the `olDestroyEvent` call."
    ];
    let params = [
        Param<"ol_event_handle_t", "Event", "event to destroy", PARAM_IN>
    ];
    let returns = [];
}

def olSyncEvent : Function {
    let desc = "Block the calling thread until an event is complete.";
    let details = [
      "`olSyncEvent` blocks until `Event` is complete. It returns immediately "
      "if `Event` is already complete.",
      "`Event` is not released. It can be passed to `olSyncEvent` and "
      "`olWaitEvents` again.",
      "`olSyncEvent` is thread safe."
    ];
    let params = [
        Param<"ol_event_handle_t", "Event", "event to wait for", PARAM_IN>
    ];
    let returns = [];
}

def olGetEventElapsedTime : Function {
    let desc = "Get the time that elapsed between the completion of two events.";
    let details = [
      "`olGetEventElapsedTime` writes to `ElapsedTime` the time in "
      "milliseconds that elapsed between the completion of `StartEvent` and "
      "the completion of `EndEvent`.",
      "Both events must have been created with "
      "`OL_EVENT_FLAGS_ENABLE_PROFILING`.",
      "Both events must be complete, for example after a call to "
      "`olSyncEvent`.",
      "The queues that `StartEvent` and `EndEvent` were created on must "
      "belong to the same device. They need not be the same queue.",
      "If `StartEvent` and `EndEvent` are the same event, the elapsed time "
      "is 0.",
      "If `olGetEventElapsedTime` fails, `ElapsedTime` is not written.",
      "`olGetEventElapsedTime` is thread safe."
    ];
    let params = [
        Param<"ol_event_handle_t", "StartEvent", "event that marks the start of the measured interval", PARAM_IN>,
        Param<"ol_event_handle_t", "EndEvent", "event that marks the end of the measured interval", PARAM_IN>,
        Param<"float*", "ElapsedTime", "receives the elapsed time in milliseconds", PARAM_OUT>
    ];
    let returns = [
        Return<"OL_ERRC_INVALID_ARGUMENT", [
            "`StartEvent` or `EndEvent` was not created with `OL_EVENT_FLAGS_ENABLE_PROFILING`"
        ]>,
        Return<"OL_ERRC_INVALID_DEVICE", [
            "`StartEvent` and `EndEvent` were created on queues of different devices"
        ]>,
        Return<"OL_ERRC_UNSUPPORTED", [
            "Event profiling is not supported by the platform"
        ]>
    ];
}

def ol_event_info_t : Enum {
  let desc = "Supported event info.";
  let is_typed = 1;
  let etors = [
    TaggedEtor<"QUEUE", "ol_queue_handle_t", "The queue that was passed to `olCreateEvent`.">,
    TaggedEtor<"IS_COMPLETE", "bool", "True if the event is complete, that is, all work submitted to the queue before the `olCreateEvent` call has completed.">,
  ];
}

def olGetEventInfo : Function {
  let desc = "Query a property of an event.";
  let details = [
    "`olGetEventInfo` writes the value of the property `PropName` of `Event` "
    "to `PropValue`.",
    "`PropSize` is the size in bytes of the storage pointed to by "
    "`PropValue`. It must be at least the number of bytes that "
    "`olGetEventInfo` needs to store the value of `PropName`, which "
    "`olGetEventInfoSize` reports. A larger `PropSize` is accepted.",
    "`ol_event_info_t` describes each property.",
    "The queue that `Event` was created on must still exist. After that "
    "queue is destroyed, `Event` must not be passed to `olGetEventInfo`.",
    "`olGetEventInfo` is thread safe."
  ];
  let params = [
    Param<"ol_event_handle_t", "Event", "event to query", PARAM_IN>,
    Param<"ol_event_info_t", "PropName", "property to retrieve", PARAM_IN>,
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
      "`PropName` is not a valid `ol_event_info_t` value"
    ]>
  ];
}

def olGetEventInfoSize : Function {
  let desc = "Query the storage size of an event property.";
  let details = [
    "`olGetEventInfoSize` writes to `PropSizeRet` the number of bytes that "
    "`olGetEventInfo` needs to return the property `PropName` of `Event`.",
    "The queue that `Event` was created on must still exist. After that "
    "queue is destroyed, `Event` must not be passed to `olGetEventInfoSize`.",
    "`olGetEventInfoSize` is thread safe."
  ];
  let params = [
    Param<"ol_event_handle_t", "Event", "event to query", PARAM_IN>,
    Param<"ol_event_info_t", "PropName", "property to query", PARAM_IN>,
    Param<"size_t*", "PropSizeRet", "receives the required size in bytes", PARAM_OUT>
  ];
  let returns = [
    Return<"OL_ERRC_INVALID_ENUMERATION", [
      "`PropName` is not a valid `ol_event_info_t` value"
    ]>
  ];
}

%feature("docstring",
"The value a function produced when the user stepped out of it, either a
normal return value or an error return.

Error returns are for languages where a function hands an error back to its
caller through a channel separate from its normal return value, such as
Swift's ``throws``. They are not C++ or Objective-C exceptions: an exception
that unwinds through a function is not reported as that function's error
return.

LLDB currently only gathers this when the user explicitly steps out of a
function (e.g. with ``thread step-out``). It is not gathered when a step-in
or step-over leaves a function.

See :py:meth:`SBThread.GetStopReturnValueInfo`."
) lldb::SBStopReturnValue;

%feature("docstring", "Returns False if the thread didn't stop because the user stepped out of a function, or if LLDB couldn't find the function's return value or error return."
) lldb::SBStopReturnValue::IsValid;
%feature("docstring", "Returns the function's return value or error return. If LLDB found the value but couldn't reconstruct it, the error is reported by the value's GetError."
) lldb::SBStopReturnValue::GetValue;
%feature("docstring", "Returns True if the value is an error return rather than a normal return value."
) lldb::SBStopReturnValue::IsErrorReturn;

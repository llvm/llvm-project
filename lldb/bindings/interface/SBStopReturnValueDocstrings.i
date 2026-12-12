%feature("docstring",
"What the function a thread stepped out of returned or threw.
See :py:meth:`SBThread.GetStopReturnValueInfo`."
) lldb::SBStopReturnValue;

%feature("docstring", "Returns False if the thread didn't stop because it stepped out of a function, or if the function neither returned nor threw a value LLDB could find."
) lldb::SBStopReturnValue::IsValid;
%feature("docstring", "Returns the value the function returned or threw. If LLDB found the value but couldn't reconstruct it, the error is reported by the value's GetError."
) lldb::SBStopReturnValue::GetValue;
%feature("docstring", "Returns True if the value is an error the function threw rather than a value it returned."
) lldb::SBStopReturnValue::IsThrownError;

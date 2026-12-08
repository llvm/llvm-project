typedef int (*debug_callee) (int);

int
no_debug_caller_intermediate(int input, debug_callee callee)
{
  int return_value = 0;
  return_value = callee(input);
  return return_value;
}

int side_call(int input)
{
  return input;
}

int
no_debug_caller (int input, debug_callee callee)
{
  int return_value = 0;
  return_value = no_debug_caller_intermediate (input, callee);
  // We stop in our callee function (which has debug info
  // in the test.  Then we step out from there using "step out
  // avoids no debug info" so we should step out from
  // no_debug_caller_intermediate all the way back to main.
  // We're calling no_debug_caller_intermediate again here
  // because we want to make sure there's no our previous
  // step out return breakpoint doesn't get in our way as
  // we step "the rest of the way out".
  return_value += no_debug_caller_intermediate(input, side_call);
  return return_value;
}

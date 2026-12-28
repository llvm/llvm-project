/*
   lldb.swig

   This is the input file for SWIG, to create the appropriate C++ wrappers and
   functions for various scripting languages, to enable them to call the
   liblldb Script Bridge functions.
*/

/* Define our module docstring. */
%define DOCSTRING
"The lldb module contains the public APIs for Python binding.

Some of the important classes are described here:

* :py:class:`SBTarget`: Represents the target program running under the debugger.
* :py:class:`SBProcess`: Represents the process associated with the target program.
* :py:class:`SBThread`: Represents a thread of execution. :py:class:`SBProcess` contains SBThreads.
* :py:class:`SBFrame`: Represents one of the stack frames associated with a thread. :py:class:`SBThread`
  contains SBFrame(s).
* :py:class:`SBSymbolContext`: A container that stores various debugger related info.
* :py:class:`SBValue`: Represents the value of a variable, a register, or an expression.
* :py:class:`SBModule`: Represents an executable image and its associated object and symbol
  files.  :py:class:`SBTarget` contains SBModule.
* :py:class:`SBBreakpoint`: Represents a logical breakpoint and its associated settings.
  :py:class:`SBTarget` contains SBBreakpoints.
* :py:class:`SBSymbol`: Represents the symbol possibly associated with a stack frame.
* :py:class:`SBCompileUnit`: Represents a compilation unit, or compiled source file.
* :py:class:`SBFunction`: Represents a generic function, which can be inlined or not.
* :py:class:`SBBlock`: Represents a lexical block. :py:class:`SBFunction` contains SBBlocks.
* :py:class:`SBLineEntry`: Specifies an association with a contiguous range of instructions
  and a source file location. :py:class:`SBCompileUnit` contains SBLineEntry.

The different enums in the `lldb` module are described in :doc:`python_api_enums`.

"
%enddef

/*
Since version 3.0.9, swig's logic for importing the native module has changed in
a way that is incompatible with our usage of the python module as __init__.py
(See swig bug #769).  Fortunately, since version 3.0.11, swig provides a way for
us to override the module import logic to suit our needs. This does that.

Older swig versions will simply ignore this setting.
*/
%define MODULEIMPORT
"try:
    # Try an absolute import first.  If we're being loaded from lldb,
    # _lldb should be a built-in module.
    import $module
except ImportError:
    # Relative import should work if we are being loaded by Python.
    # The cpython module built by swig is pushed one level down into
    # the native submodule, because at this point the interpreter
    # is still constructing the lldb module itself.
    # Simply importing anything using `from . import` constitutes
    # a cyclic importing.
    from .native import $module"
%enddef

// The name of the module to be created.
%module(docstring=DOCSTRING, moduleimport=MODULEIMPORT) lldb

// Parameter types will be used in the autodoc string.
%feature("autodoc", "1");

// Match the documentation-link aliases in docs/doxygen.cfg.in, using Sphinx
// references for the generated Python docstrings. The trailing space separates
// the expansion from the text following the command.
%feature("doxygen:alias:lldbformatting") ":doc:`/use/formatting` ";

#if SWIG_VERSION >= 0x040500
%feature("python:annotations", "typing");

// The default pytyping entry maps to `typing.Any`. Use the proxy names here.
// They might generate incorrect annotations (`SWIGTYPE_*`) in more complex scenarios.
%typemap(pytyping) SWIGTYPE      "$&pytypename";
%typemap(pytyping) SWIGTYPE []   "typing.Optional[$pytypename]";
%typemap(pytyping) SWIGTYPE *    "typing.Optional[$pytypename]";
%typemap(pytyping) SWIGTYPE &    "$pytypename";
%typemap(pytyping) SWIGTYPE &&   "$pytypename";
%typemap(pytyping) enum SWIGTYPE "int";

// Exclude operator==/!=. They generate `__eq__(self, rhs: T) -> bool`.
// However, `rhs` should be `object`.
%feature("python:annotations", "0") operator==;
%feature("python:annotations", "0") operator!=;

// OUTPUT/INOUT is not supported by the typing annotations right now.
%feature("python:annotations", "0") lldb::SBDebugger::GetProgressFromEvent;
%feature("python:annotations", "0") lldb::SBDebugger::RunCommandInterpreter;
%feature("python:annotations", "0") lldb::SBFile::Read;
%feature("python:annotations", "0") lldb::SBFile::Write;
#else
// Make sure `typing` is imported in all cases (Swig < 4.5.0).
%pythoncode %{
import typing
%}
#endif // SWIG_VERSION >= 0x040500

// Include lldb-python first as it sets Py_LIMITED_API.
%begin %{
#include "../source/Plugins/ScriptInterpreter/Python/lldb-python.h"

// SWIG shares its runtime types between interpreters. Only an immutable type
// keeps one version tag for all of them (swig/swig#3567).
static const unsigned long g_lldb_tpflags_default = Py_TPFLAGS_DEFAULT;
#undef Py_TPFLAGS_DEFAULT
// Bit 8 is Py_TPFLAGS_IMMUTABLETYPE. Python older than 3.10 neither defines
// nor uses it.
#define Py_TPFLAGS_DEFAULT (g_lldb_tpflags_default | (1UL << 8))
%}

// SWIG keeps one proxy class per type and one type table for the whole
// process, while every Python interpreter has its own proxy classes. Keep the
// classes per interpreter and let the first interpreter to import this module
// own everything SWIG shares.
%{
#include <cassert>

/// Returns a borrowed reference to the current interpreter's proxy classes,
/// keyed by the address of their swig_type_info.
static PyObject *LLDBSwigProxyClasses() {
  static const char *g_name = "_lldb_swig_proxy_classes";
  PyObject *classes = PySys_GetObject(g_name);
  if (!classes) {
    classes = PyDict_New();
    if (!classes || PySys_SetObject(g_name, classes) != 0) {
      Py_XDECREF(classes);
      return nullptr;
    }
    // sys keeps it alive.
    Py_DECREF(classes);
  }
  return classes;
}

static PyObject *LLDBSwigNewProxyInstance(PyObject *, PyObject *key) {
  PyObject *classes = LLDBSwigProxyClasses();
  PyObject *cls = classes ? PyDict_GetItemWithError(classes, key) : nullptr;
  if (!cls) {
    if (!PyErr_Occurred())
      PyErr_SetString(PyExc_RuntimeError,
                      "the lldb module is not imported in this interpreter");
    return nullptr;
  }
  PyObject *args = PyTuple_New(0);
  if (!args)
    return nullptr;
  newfunc new_fn = (newfunc)PyType_GetSlot((PyTypeObject *)cls, Py_tp_new);
  PyObject *instance = new_fn((PyTypeObject *)cls, args, nullptr);
  Py_DECREF(args);
  return instance;
}

static PyMethodDef g_lldb_swig_new_proxy_instance = {
    "new_proxy_instance", LLDBSwigNewProxyInstance, METH_O, nullptr};

#ifndef NDEBUG
// Python 3.8 lacks PyInterpreterState_Get. A build against it cannot link to
// the function, and a newer build running on it cannot call the function.
// FIXME: Remove the declaration and both version checks when Python 3.9
// becomes the minimum.
#if PY_VERSION_HEX >= 0x03090000 && defined(Py_LIMITED_API) &&                 \
    Py_LIMITED_API < 0x03090000
extern "C" PyAPI_FUNC(PyInterpreterState *) PyInterpreterState_Get(void);
#endif

static bool LLDBSwigInMainInterpreter() {
#if PY_VERSION_HEX >= 0x03090000
  PyObject *hexversion = PySys_GetObject("hexversion");
  if (hexversion && PyLong_AsLong(hexversion) >= 0x03090000)
    return PyInterpreterState_GetID(PyInterpreterState_Get()) == 0;
#endif
  return true;
}
#endif

static void LLDBSwigRegisterProxyClass(swig_type_info *type, PyObject *cls) {
  PyObject *classes = LLDBSwigProxyClasses();
  PyObject *key = PyLong_FromVoidPtr(type);
  if (!classes || !key || PyDict_SetItem(classes, key, cls) != 0) {
    Py_XDECREF(key);
    return;
  }

  // The first registration serves every interpreter: it instantiates the class
  // the current interpreter registered. Its objects must outlive every other
  // interpreter, which only the main interpreter guarantees.
  if (!type->owndata) {
    assert(LLDBSwigInMainInterpreter() &&
           "lldb first imported outside the main interpreter");
    if (SwigPyClientData *data = SwigPyClientData_New(cls)) {
      Py_XDECREF(data->newraw);
      Py_XDECREF(data->newargs);
      data->newraw =
          PyCFunction_NewEx(&g_lldb_swig_new_proxy_instance, nullptr, nullptr);
      data->newargs = PyTuple_Pack(1, key);
      SWIG_TypeNewClientData(type, data);
    }
  }
  Py_DECREF(key);
}

#undef SWIG_NewClientData
#define SWIG_NewClientData(obj) (obj)
#define SWIG_TypeNewClientData(type, cls) LLDBSwigRegisterProxyClass(type, cls)

// Publishing the type table again releases the previous capsule, whose
// destructor frees the class data of every type.
static bool g_lldb_swig_module_published = false;
#undef SWIG_GetModule
#define SWIG_GetModule(clientdata)                                             \
  (g_lldb_swig_module_published                                                \
       ? &swig_module                                                          \
       : (g_lldb_swig_module_published = true,                                 \
          SWIG_Python_GetModule(clientdata)))

// SWIG's Python type query finds the type table through a module only the
// first interpreter can import (swig/swig#3535). The table itself is global.
#undef SWIG_TypeQuery
#define SWIG_TypeQuery(name)                                                   \
  SWIG_TypeQueryModule(&swig_module, &swig_module, name)
%}

%pythoncode%{
import uuid
import re
import os
%}

// Include the version of swig that was used to generate this interface.
%define EMBED_VERSION(VERSION)
%pythoncode%{
# SWIG_VERSION is written as a single hex number, but the components of it are
# meant to be interpreted in decimal. So, 0x030012 is swig 3.0.12, and not
# 3.0.18.
def _to_int(hex):
    return hex // 0x10 % 0x10 * 10 + hex % 0x10
swig_version = (_to_int(VERSION // 0x10000), _to_int(VERSION // 0x100), _to_int(VERSION))
del _to_int
%}
%enddef
EMBED_VERSION(SWIG_VERSION)

%include <std_string.i>
%include "python-typemaps.swig"
%include "macros.swig"
%include "headers.swig"

%{
#include "../source/Plugins/ScriptInterpreter/Python/PythonDataObjects.h"
#include "../source/Plugins/ScriptInterpreter/Python/SWIGPythonBridge.h"
#include "../bindings/python/python-swigsafecast.swig"
using namespace lldb_private;
using namespace lldb_private::python;
using namespace lldb;
%}

%include "interfaces.swig"
%include "python-extensions.swig"
%include "python-wrapper.swig"

%pythoncode%{
debugger_unique_id = 0
SBDebugger.Initialize()
debugger: "typing.Optional[SBDebugger]" = None
target: "typing.Optional[SBTarget]" = None
process: "typing.Optional[SBProcess]" = None
thread: "typing.Optional[SBThread]" = None
frame: "typing.Optional[SBFrame]" = None
%}

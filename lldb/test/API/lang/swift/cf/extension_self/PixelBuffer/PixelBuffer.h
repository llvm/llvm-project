// CoreVideo's declarations of CVPixelBuffer, which Swift imports as a class.
// The names matter: Clang debug info doesn't record the objc_bridge attribute,
// so without the Clang importer a CF type is only recognized by its name.
#include <CoreFoundation/CoreFoundation.h>

typedef struct CF_BRIDGED_TYPE(id) __CVBuffer *CVBufferRef
    __attribute__((swift_attr("@_nonSendable")));
typedef CVBufferRef CVImageBufferRef;
typedef CVImageBufferRef CVPixelBufferRef
    __attribute__((swift_attr("@_nonSendable")));

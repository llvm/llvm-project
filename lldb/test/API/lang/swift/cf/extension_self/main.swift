import CoreFoundation
import PixelBuffer

extension CVPixelBuffer {
  func foo() {
    let address = unsafeBitCast(self, to: UInt.self)
    print(address, self) // break here
  }
}

func createPixelBuffer() -> CVPixelBuffer {
  // Any Core Foundation object will do for an instance.
  let data = CFDataCreate(kCFAllocatorDefault, nil, 0)!
  return unsafeBitCast(data, to: CVPixelBuffer.self)
}

func main() {
  let b = createPixelBuffer()
  b.foo()
  print(b)
}

main()

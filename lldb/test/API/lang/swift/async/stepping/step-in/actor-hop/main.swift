actor Counter {
  var count = 0

  func bump() {
    count += 1
  }
}

@MainActor var mainActorCount = 0

@MainActor func mainActorBump() {
  mainActorCount += 1
}

func callActorMethod(_ counter: Counter) async {
  await counter.bump() // break actor
}

func callActorMethodInLoop(_ counter: Counter) async {
  for _ in 0..<2 {
    await counter.bump() // break loop
  }
}

func callMainActorFunction() async {
  await mainActorBump() // break main actor
}

@main enum entry {
  static func main() async {
    let counter = Counter()
    await callActorMethod(counter)
    await callActorMethodInLoop(counter)
    await Task.detached { await callMainActorFunction() }.value
  }
}

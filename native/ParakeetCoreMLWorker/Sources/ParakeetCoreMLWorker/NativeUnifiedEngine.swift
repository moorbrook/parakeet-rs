import CoreML
import FluidAudio
import Foundation

/// Direct Parakeet Unified offline engine owned by `ParakeetCoreMLWorker`.
///
/// Replaces wrapping N separate `UnifiedAsrManager` instances with one shared
/// `NativeMelExtractor`, one `NativeRnntDecoder`, one `Tokenizer`, and one
/// `MLModel` per needed encoder window:
/// - Upgrades `ios17` symmetric-int8 encoders to `ios18` via
///   `Ios18EncoderCache` when loading on GPU-capable compute units.
/// - Skips loading an unused 15 s short-regime encoder when split compute
///   units + buckets already cover every utterance below `longRegimeSeconds`.
/// - Routes short tail windows of >15 s multi-window utterances to the
///   narrowest fitting bucket instead of re-running the 15 s encoder.
final class NativeUnifiedEngine {
    struct LoadedEncoder {
        let seconds: Int
        let windowSamples: Int
        let model: MLModel
    }

    struct TokenEmission: Equatable {
        let token: Int
        var frame: Int
        let confidence: Float
    }

    private final class EncoderFeatureProvider: NSObject, MLFeatureProvider {
        private let mel: MLFeatureValue
        private let melLength: MLFeatureValue

        init(mel: MLMultiArray, melLength: MLMultiArray) {
            self.mel = MLFeatureValue(multiArray: mel)
            self.melLength = MLFeatureValue(multiArray: melLength)
        }

        var featureNames: Set<String> { ["mel", "mel_length"] }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            switch featureName {
            case "mel": mel
            case "mel_length": melLength
            default: nil
            }
        }
    }

    private let config: UnifiedConfig
    private let tokenizer: Tokenizer
    private let decoder: NativeRnntDecoder
    private let mel: NativeMelExtractor
    private let buckets: [LoadedEncoder]
    private let bucketWindows: [Int]
    private let shortFallbackEncoder: LoadedEncoder?
    private let longEncoder: LoadedEncoder
    private let shortComputeUnits: MLComputeUnits
    private let longComputeUnits: MLComputeUnits
    private let longRegimeSamples: Int

    private let spliceSafeTokenIds: Set<Int>?
    private let caseVariantIds: [Int: Int]?

    var bucketDescriptions: [String] {
        buckets.map { "\($0.seconds)s" }
    }

    static func load(
        modelDirectory: URL,
        requestedBuckets: [Int]?,
        shortComputeUnits: MLComputeUnits,
        longComputeUnits: MLComputeUnits,
        longRegimeSeconds: Int,
        bias: ContextBiasStore
    ) async throws -> NativeUnifiedEngine {
        let config = UnifiedConfig(offlineWindowSeconds: 15)
        bias.blankIndex = config.blankIdx

        let tokenizer = try Tokenizer(
            vocabPath: modelDirectory.appendingPathComponent(ModelNames.ParakeetUnified.vocab))
        let decoder = try NativeRnntDecoder(
            modelDirectory: modelDirectory, config: config, bias: bias)
        let mel = NativeMelExtractor()

        let discovered =
            requestedBuckets
            ?? EncoderBuckets.availableWindows(in: modelDirectory, precision: .int8)
        let splitRegimes = shortComputeUnits != longComputeUnits
        let longRegimeSamples = longRegimeSeconds * config.sampleRate

        // Under split compute units, buckets only serve utterances below
        // `longRegimeSeconds` (or short tail windows of long utterances).
        let windowsToLoad = discovered.sorted()

        var loadedBuckets: [LoadedEncoder] = []
        for seconds in windowsToLoad {
            let model = try await loadEncoderModel(
                directory: modelDirectory,
                windowSeconds: seconds,
                computeUnits: shortComputeUnits
            )
            loadedBuckets.append(
                LoadedEncoder(
                    seconds: seconds,
                    windowSamples: seconds * config.sampleRate,
                    model: model
                ))
        }

        let longModel = try await loadEncoderModel(
            directory: modelDirectory,
            windowSeconds: 15,
            computeUnits: longComputeUnits
        )
        let longEncoder = LoadedEncoder(
            seconds: 15,
            windowSamples: 15 * config.sampleRate,
            model: longModel
        )

        // Only load a separate 15 s short-regime encoder when split regimes
        // are active AND some utterance `< longRegimeSamples` cannot fit in
        // any loaded bucket.
        let shortFallbackEncoder: LoadedEncoder?
        if splitRegimes {
            let maxShortSample = max(longRegimeSamples - 1, 1)
            let coveredByBuckets =
                EncoderBuckets.select(from: windowsToLoad, sampleCount: maxShortSample) != nil
            if coveredByBuckets {
                shortFallbackEncoder = nil
            } else {
                let shortModel = try await loadEncoderModel(
                    directory: modelDirectory,
                    windowSeconds: 15,
                    computeUnits: shortComputeUnits
                )
                shortFallbackEncoder = LoadedEncoder(
                    seconds: 15,
                    windowSamples: 15 * config.sampleRate,
                    model: shortModel
                )
            }
        } else {
            shortFallbackEncoder = nil
        }

        return NativeUnifiedEngine(
            config: config,
            tokenizer: tokenizer,
            decoder: decoder,
            mel: mel,
            buckets: loadedBuckets,
            shortFallbackEncoder: shortFallbackEncoder,
            longEncoder: longEncoder,
            shortComputeUnits: shortComputeUnits,
            longComputeUnits: longComputeUnits,
            longRegimeSamples: longRegimeSamples
        )
    }

    private static func loadEncoderModel(
        directory: URL,
        windowSeconds: Int,
        computeUnits: MLComputeUnits
    ) async throws -> MLModel {
        let filename = ModelNames.ParakeetUnified.offlineEncoderFile(
            precision: .int8, windowSeconds: windowSeconds)
        let sourceBundle = directory.appendingPathComponent(filename, isDirectory: true)
        let prepared = Ios18EncoderCache.prepare(
            bundle: sourceBundle, computeUnits: computeUnits)
        let mlConfig = MLModelConfiguration()
        // If `Ios18EncoderCache` could not upgrade an `ios17` affine-dequantize
        // bundle under `.all`, keep FluidAudio's safe CPU+ANE guard so MPSGraph
        // cannot abort.
        if computeUnits == .all, !prepared.isSafeForGPU {
            mlConfig.computeUnits = .cpuAndNeuralEngine
        } else {
            mlConfig.computeUnits = computeUnits
        }
        return try await MLModel.load(contentsOf: prepared.bundleURL, configuration: mlConfig)
    }

    private init(
        config: UnifiedConfig,
        tokenizer: Tokenizer,
        decoder: NativeRnntDecoder,
        mel: NativeMelExtractor,
        buckets: [LoadedEncoder],
        shortFallbackEncoder: LoadedEncoder?,
        longEncoder: LoadedEncoder,
        shortComputeUnits: MLComputeUnits,
        longComputeUnits: MLComputeUnits,
        longRegimeSamples: Int
    ) {
        self.config = config
        self.tokenizer = tokenizer
        self.decoder = decoder
        self.mel = mel
        self.buckets = buckets
        self.bucketWindows = buckets.map(\.seconds)
        self.shortFallbackEncoder = shortFallbackEncoder
        self.longEncoder = longEncoder
        self.shortComputeUnits = shortComputeUnits
        self.longComputeUnits = longComputeUnits
        self.longRegimeSamples = longRegimeSamples
        self.spliceSafeTokenIds = Self.makeSpliceSafeTokenIds(vocabulary: tokenizer.vocabulary)
        self.caseVariantIds = Self.makeCaseVariantCanonicalIds(vocabulary: tokenizer.vocabulary)
    }

    func transcribe(_ samples: [Float]) throws -> String {
        try transcribeWithTimings(samples).text
    }

    func transcribeWithTimings(
        _ samples: [Float]
    ) throws -> UnifiedAsrManager.TranscriptionWithTimings {
        guard !samples.isEmpty else {
            return UnifiedAsrManager.TranscriptionWithTimings(text: "", tokenTimings: [])
        }

        let chunkSamples = EncoderBuckets.windowCapacitySamples(forWindowSeconds: 15, config: config)
        let overlapSamples = (2 * config.sampleRate / config.frameSamples) * config.frameSamples
        let strideSamples = chunkSamples - overlapSamples

        var starts = [0]
        var nextStart = strideSamples
        while nextStart < samples.count {
            if nextStart + overlapSamples < samples.count {
                starts.append(nextStart)
            }
            nextStart += strideSamples
        }

        let isLongRegime = samples.count >= longRegimeSamples
        let singleWindow = starts.count == 1
        var merged: [TokenEmission] = []

        for (windowIndex, chunkStart) in starts.enumerated() {
            let chunkEnd = min(chunkStart + chunkSamples, samples.count)
            let validCount = chunkEnd - chunkStart
            let encoder = selectEncoder(
                validCount: validCount,
                useShortRegime: singleWindow ? !isLongRegime : (windowIndex > 0 && validCount < longRegimeSamples)
            )
            let windowTokens = try transcribeWindow(
                samples: samples,
                chunkStart: chunkStart,
                validCount: validCount,
                encoder: encoder
            )
            if merged.isEmpty {
                merged = windowTokens
            } else {
                merged = Self.mergeChunks(
                    merged,
                    windowTokens,
                    frameDuration: Double(config.frameSamples) / Double(config.sampleRate),
                    overlapSeconds: 2.0,
                    spliceSafeTokenIds: spliceSafeTokenIds,
                    caseVariantIds: caseVariantIds
                )
            }
        }

        if !singleWindow {
            merged.sort { $0.frame < $1.frame }
            merged = Self.collapseSeamWordDuplicates(
                merged,
                vocabulary: tokenizer.vocabulary,
                overlapFrames: overlapSamples / config.frameSamples
            )
        }

        let text = tokenizer.decode(ids: merged.map(\.token))
        let timings = Self.tokenTimings(
            from: merged,
            secondsPerFrame: Double(config.frameSamples) / Double(config.sampleRate),
            vocabulary: tokenizer.vocabulary,
            clipDuration: Double(samples.count) / Double(config.sampleRate)
        )
        return UnifiedAsrManager.TranscriptionWithTimings(text: text, tokenTimings: timings)
    }

    private func selectEncoder(validCount: Int, useShortRegime: Bool) -> LoadedEncoder {
        let canUseShortBucket = useShortRegime || shortComputeUnits == longComputeUnits
        if canUseShortBucket,
            let seconds = EncoderBuckets.select(from: bucketWindows, sampleCount: validCount),
            let bucket = buckets.first(where: { $0.seconds == seconds })
        {
            return bucket
        }
        if useShortRegime, let shortFallbackEncoder {
            return shortFallbackEncoder
        }
        return longEncoder
    }

    private func transcribeWindow(
        samples: [Float],
        chunkStart: Int,
        validCount: Int,
        encoder: LoadedEncoder
    ) throws -> [TokenEmission] {
        let (melArray, melLength) = try samples.withUnsafeBufferPointer { buf in
            try mel.features(
                samples: buf.baseAddress! + chunkStart,
                validCount: validCount,
                windowSamples: encoder.windowSamples
            )
        }

        let output = try encoder.model.prediction(
            from: EncoderFeatureProvider(mel: melArray, melLength: melLength)
        )
        guard let encoded = output.featureValue(for: "encoder")?.multiArrayValue,
            let encodedLength = output.featureValue(for: "encoder_length")?.multiArrayValue
        else {
            throw ASRError.processingFailed("Unified encoder failed to produce output")
        }

        try decoder.reset()
        let frameCount = min(encodedLength[0].intValue, encoded.shape[2].intValue)
        let emissions = try decoder.decode(
            encoded: encoded,
            frameRange: 0..<frameCount,
            globalFrameOffset: chunkStart / config.frameSamples
        )
        return emissions.map {
            TokenEmission(token: $0.token, frame: $0.frame, confidence: $0.prob)
        }
    }

    // MARK: - Overlap merge & timings (matching FluidAudio's UnifiedAsrManager / ChunkProcessor)

    private struct IndexedToken {
        let index: Int
        let token: TokenEmission
        let start: Double
        let end: Double
    }

    static func makeSpliceSafeTokenIds(vocabulary: [Int: String]) -> Set<Int>? {
        guard !vocabulary.isEmpty else { return nil }
        var ids = Set<Int>()
        for (id, piece) in vocabulary where isSpliceSafePiece(piece) {
            ids.insert(id)
        }
        return ids
    }

    static func isSpliceSafePiece(_ piece: String) -> Bool {
        guard !piece.isEmpty else { return false }
        if piece.hasPrefix("\u{2581}") || piece.hasPrefix(" ") { return true }
        return piece.unicodeScalars.allSatisfy { scalar in
            CharacterSet.punctuationCharacters.contains(scalar)
                || CharacterSet.symbols.contains(scalar)
        }
    }

    static func makeCaseVariantCanonicalIds(vocabulary: [Int: String]) -> [Int: Int]? {
        guard !vocabulary.isEmpty else { return nil }
        var groups: [String: [Int]] = [:]
        for (id, piece) in vocabulary {
            groups[piece.lowercased(), default: []].append(id)
        }
        var canonical: [Int: Int] = [:]
        for (folded, ids) in groups where ids.count > 1 {
            let winner = ids.first { vocabulary[$0] == folded } ?? ids.min()!
            for id in ids { canonical[id] = winner }
        }
        return canonical.isEmpty ? nil : canonical
    }

    static func mergeChunks(
        _ left: [TokenEmission],
        _ right: [TokenEmission],
        frameDuration: Double,
        overlapSeconds: Double,
        spliceSafeTokenIds: Set<Int>?,
        caseVariantIds: [Int: Int]?
    ) -> [TokenEmission] {
        if left.isEmpty { return right }
        if right.isEmpty { return left }

        let halfOverlap = overlapSeconds / 2.0
        func startTime(_ t: TokenEmission) -> Double { Double(t.frame) * frameDuration }
        func endTime(_ t: TokenEmission) -> Double { startTime(t) + frameDuration }

        let leftEndTime = endTime(left.last!)
        let rightStartTime = startTime(right.first!)
        if leftEndTime <= rightStartTime { return left + right }

        let overlapLeft: [IndexedToken] = left.enumerated().compactMap { offset, token in
            let s = startTime(token)
            let e = s + frameDuration
            guard e > rightStartTime - overlapSeconds else { return nil }
            return IndexedToken(index: offset, token: token, start: s, end: e)
        }
        let overlapRight: [IndexedToken] = right.enumerated().compactMap { offset, token in
            let s = startTime(token)
            guard s < leftEndTime + overlapSeconds else { return nil }
            return IndexedToken(index: offset, token: token, start: s, end: s + frameDuration)
        }

        guard overlapLeft.count >= 2, overlapRight.count >= 2 else {
            return mergeByMidpoint(
                left: left, right: right, leftEndTime: leftEndTime, rightStartTime: rightStartTime,
                frameDuration: frameDuration, spliceSafeTokenIds: spliceSafeTokenIds)
        }

        func matches(_ l: IndexedToken, _ r: IndexedToken) -> Bool {
            let idMatch: Bool
            if l.token.token == r.token.token {
                idMatch = true
            } else if let map = caseVariantIds,
                let lc = map[l.token.token], let rc = map[r.token.token]
            {
                idMatch = lc == rc
            } else {
                idMatch = false
            }
            return idMatch && abs(l.start - r.start) < halfOverlap
        }

        let minimumPairs = max(overlapLeft.count / 2, 1)
        let contiguous = findContiguousMatches(left: overlapLeft, right: overlapRight, matcher: matches)
        if contiguous.count >= minimumPairs {
            return mergeUsingMatches(
                matches: contiguous,
                overlapLeft: overlapLeft,
                overlapRight: overlapRight,
                left: left,
                right: right,
                spliceSafeTokenIds: spliceSafeTokenIds
            )
        }

        let lcs = findLCS(left: overlapLeft, right: overlapRight, matcher: matches)
        guard !lcs.isEmpty else {
            return mergeByMidpoint(
                left: left, right: right, leftEndTime: leftEndTime, rightStartTime: rightStartTime,
                frameDuration: frameDuration, spliceSafeTokenIds: spliceSafeTokenIds)
        }
        return mergeUsingMatches(
            matches: lcs,
            overlapLeft: overlapLeft,
            overlapRight: overlapRight,
            left: left,
            right: right,
            spliceSafeTokenIds: spliceSafeTokenIds
        )
    }

    private static func findContiguousMatches(
        left: [IndexedToken],
        right: [IndexedToken],
        matcher: (IndexedToken, IndexedToken) -> Bool
    ) -> [(Int, Int)] {
        var best: [(Int, Int)] = []
        for i in 0..<left.count {
            for j in 0..<right.count where matcher(left[i], right[j]) {
                var current: [(Int, Int)] = []
                var k = i
                var l = j
                while k < left.count, l < right.count, matcher(left[k], right[l]) {
                    current.append((k, l))
                    k += 1
                    l += 1
                }
                if current.count > best.count { best = current }
            }
        }
        return best
    }

    private static func findLCS(
        left: [IndexedToken],
        right: [IndexedToken],
        matcher: (IndexedToken, IndexedToken) -> Bool
    ) -> [(Int, Int)] {
        let m = left.count
        let n = right.count
        var dp = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        for i in 1...m {
            for j in 1...n {
                if matcher(left[i - 1], right[j - 1]) {
                    dp[i][j] = dp[i - 1][j - 1] + 1
                } else {
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
                }
            }
        }
        var pairs: [(Int, Int)] = []
        var i = m
        var j = n
        while i > 0 && j > 0 {
            if matcher(left[i - 1], right[j - 1]) {
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
            } else if dp[i - 1][j] > dp[i][j - 1] {
                i -= 1
            } else {
                j -= 1
            }
        }
        return pairs.reversed()
    }

    private static func mergeUsingMatches(
        matches: [(Int, Int)],
        overlapLeft: [IndexedToken],
        overlapRight: [IndexedToken],
        left: [TokenEmission],
        right: [TokenEmission],
        spliceSafeTokenIds: Set<Int>?
    ) -> [TokenEmission] {
        let leftIndices = matches.map { overlapLeft[$0.0].index }
        let rightIndices = matches.map { overlapRight[$0.1].index }
        var result: [TokenEmission] = []

        if let firstLeft = leftIndices.first, firstLeft > 0 {
            result.append(contentsOf: left[..<firstLeft])
        }
        for idx in 0..<matches.count {
            let li = leftIndices[idx]
            let ri = rightIndices[idx]
            result.append(left[li])
            guard idx < matches.count - 1 else { continue }
            let nextLi = leftIndices[idx + 1]
            let nextRi = rightIndices[idx + 1]
            let gapLeft = nextLi > li + 1 ? Array(left[(li + 1)..<nextLi]) : []
            let gapRight = nextRi > ri + 1 ? Array(right[(ri + 1)..<nextRi]) : []
            result.append(contentsOf: gapRight.count > gapLeft.count ? gapRight : gapLeft)
        }

        if let lastRight = rightIndices.last, lastRight + 1 < right.count {
            let tail = right[(lastRight + 1)...]
            if let safeIds = spliceSafeTokenIds,
                let firstTail = tail.first,
                !safeIds.contains(firstTail.token)
            {
                if let wordStart = wordInitialIndex(in: right, endingAt: lastRight, safeIds: safeIds),
                    popSeamWord(from: &result, safeIds: safeIds)
                {
                    result.append(contentsOf: right[wordStart...])
                } else {
                    if let lastLeft = leftIndices.last {
                        var cursor = lastLeft + 1
                        while cursor < left.count, !safeIds.contains(left[cursor].token) {
                            result.append(left[cursor])
                            cursor += 1
                        }
                    }
                    if let resume = tail.firstIndex(where: { safeIds.contains($0.token) }) {
                        result.append(contentsOf: tail[resume...])
                    } else {
                        result.append(contentsOf: tail)
                    }
                }
            } else {
                result.append(contentsOf: tail)
            }
        }
        return result
    }

    private static func wordInitialIndex(
        in stream: [TokenEmission], endingAt anchor: Int, safeIds: Set<Int>
    ) -> Int? {
        var index = anchor
        while index >= 0 {
            if safeIds.contains(stream[index].token) { return index }
            index -= 1
        }
        return nil
    }

    private static func popSeamWord(
        from result: inout [TokenEmission], safeIds: Set<Int>
    ) -> Bool {
        var cursor = result.count - 1
        while cursor >= 0 {
            if safeIds.contains(result[cursor].token) {
                result.removeLast(result.count - cursor)
                return true
            }
            cursor -= 1
        }
        return false
    }

    private static func mergeByMidpoint(
        left: [TokenEmission],
        right: [TokenEmission],
        leftEndTime: Double,
        rightStartTime: Double,
        frameDuration: Double,
        spliceSafeTokenIds: Set<Int>?
    ) -> [TokenEmission] {
        let cutoff = (leftEndTime + rightStartTime) / 2.0
        var leftEnd = left.firstIndex { Double($0.frame) * frameDuration >= cutoff } ?? left.count
        var rightStart = right.firstIndex { Double($0.frame) * frameDuration >= cutoff } ?? right.count
        if let safeIds = spliceSafeTokenIds {
            if leftEnd > 0 {
                while leftEnd < left.count, !safeIds.contains(left[leftEnd].token) {
                    leftEnd += 1
                }
            }
            var scan = rightStart
            while scan < right.count, !safeIds.contains(right[scan].token) {
                scan += 1
            }
            if scan < right.count { rightStart = scan }
        }
        return Array(left[..<leftEnd]) + Array(right[rightStart...])
    }

    static func collapseSeamWordDuplicates(
        _ tokens: [TokenEmission],
        vocabulary: [Int: String],
        overlapFrames: Int
    ) -> [TokenEmission] {
        guard !vocabulary.isEmpty, tokens.count > 1 else { return tokens }
        func piece(_ id: Int) -> String { vocabulary[id] ?? "" }
        func startsWord(_ id: Int) -> Bool {
            let p = piece(id)
            return p.hasPrefix("\u{2581}") || p.hasPrefix(" ")
        }

        struct Word {
            var tokens: [TokenEmission]
            var core: String
            var startFrame: Int
            var endsSentence: Bool
        }

        var words: [Word] = []
        for token in tokens {
            if words.isEmpty || startsWord(token.token) {
                words.append(Word(tokens: [token], core: "", startFrame: token.frame, endsSentence: false))
            } else {
                words[words.count - 1].tokens.append(token)
            }
        }

        let strippable = CharacterSet.punctuationCharacters.union(.whitespaces)
        for index in words.indices {
            var text = ""
            for token in words[index].tokens {
                var p = piece(token.token)
                if p.hasPrefix("\u{2581}") { p.removeFirst() }
                else if p.hasPrefix(" ") { p.removeFirst() }
                text += p
            }
            words[index].core = text.trimmingCharacters(in: strippable)
            if let last = text.last { words[index].endsSentence = ".?!:".contains(last) }
        }

        var keep = [Bool](repeating: true, count: words.count)
        var lastKept = -1
        for index in words.indices {
            guard lastKept >= 0 else {
                lastKept = index
                continue
            }
            let prev = words[lastKept]
            let curr = words[index]
            let isDup =
                !prev.core.isEmpty && !curr.core.isEmpty
                && prev.core != curr.core
                && prev.core.lowercased() == curr.core.lowercased()
                && curr.core.first?.isLetter == true
                && !prev.endsSentence
                && curr.startFrame - prev.startFrame <= overlapFrames
            guard isDup else {
                lastKept = index
                continue
            }
            if curr.core == curr.core.lowercased(), prev.core != prev.core.lowercased() {
                keep[lastKept] = false
                lastKept = index
            } else {
                keep[index] = false
            }
        }

        var result: [TokenEmission] = []
        result.reserveCapacity(tokens.count)
        for index in words.indices where keep[index] {
            result.append(contentsOf: words[index].tokens)
        }
        return result
    }

    static func tokenTimings(
        from emissions: [TokenEmission],
        secondsPerFrame: Double,
        vocabulary: [Int: String],
        clipDuration: Double
    ) -> [TokenTiming] {
        var timings: [TokenTiming] = []
        timings.reserveCapacity(emissions.count)
        for emission in emissions {
            guard let piece = vocabulary[emission.token] else { continue }
            let start = Double(emission.frame) * secondsPerFrame
            if let last = timings.indices.last, timings[last].endTime > start {
                let prev = timings[last]
                timings[last] = TokenTiming(
                    token: prev.token, tokenId: prev.tokenId,
                    startTime: prev.startTime, endTime: max(prev.startTime, start),
                    confidence: prev.confidence
                )
            }
            timings.append(
                TokenTiming(
                    token: piece.replacingOccurrences(of: "\u{2581}", with: " "),
                    tokenId: emission.token,
                    startTime: start,
                    endTime: start + secondsPerFrame,
                    confidence: emission.confidence
                )
            )
        }
        if let last = timings.indices.last, timings[last].endTime > clipDuration {
            let prev = timings[last]
            timings[last] = TokenTiming(
                token: prev.token, tokenId: prev.tokenId,
                startTime: prev.startTime, endTime: max(prev.startTime, clipDuration),
                confidence: prev.confidence
            )
        }
        return timings
    }
}

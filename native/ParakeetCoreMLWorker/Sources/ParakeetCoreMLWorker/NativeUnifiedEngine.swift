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

    private let wordStartTokenIds: Set<Int>?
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
        self.wordStartTokenIds = Self.makeWordStartTokenIds(vocabulary: tokenizer.vocabulary)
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
                    wordStartTokenIds: wordStartTokenIds,
                    caseVariantIds: caseVariantIds,
                    vocabulary: tokenizer.vocabulary,
                    overlapStartFrame: chunkStart / config.frameSamples
                )
            }
        }

        if !singleWindow {
            Self.enforceMonotonicFrames(&merged)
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

    // MARK: - Whole-word overlap merge & timings

    /// A complete decoded word grouped from consecutive BPE tokens so decimals
    /// (`3.5`), dates (`1/5`), multi-piece words (`Decision`, `walking`), and
    /// attached trailing punctuation stay atomic across window joins.
    private struct StreamWord {
        var tokens: [TokenEmission]
        let text: String
        let core: String
        let startsExplicitly: Bool
        let isPunctOnly: Bool
        let startFrame: Int
        let endFrame: Int  // half-open [startFrame, endFrame)
    }

    private struct IndexedWord {
        let wordIndex: Int
        let word: StreamWord
    }

    private struct MergedWord {
        var word: StreamWord
        let fromLeft: Bool
        let fromRight: Bool
    }

    /// Tokens that explicitly open a new word (`▁` or leading space).
    /// Punctuation and symbols without a word-start marker (such as `.` inside
    /// `3.5` or `/` inside `1/5`) are NOT word starts.
    static func makeWordStartTokenIds(vocabulary: [Int: String]) -> Set<Int>? {
        guard !vocabulary.isEmpty else { return nil }
        var ids = Set<Int>()
        for (id, piece) in vocabulary where isWordStartPiece(piece) {
            ids.insert(id)
        }
        return ids
    }

    static func isWordStartPiece(_ piece: String) -> Bool {
        guard !piece.isEmpty else { return false }
        return piece.hasPrefix("\u{2581}") || piece.hasPrefix(" ")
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

    /// Preserve lexical token order while clamping timestamps so reported frame
    /// positions are non-decreasing (never sorting tokens out of sentence order).
    static func enforceMonotonicFrames(_ tokens: inout [TokenEmission]) {
        guard tokens.count > 1 else { return }
        for i in 1..<tokens.count {
            if tokens[i].frame < tokens[i - 1].frame {
                tokens[i].frame = tokens[i - 1].frame
            }
        }
    }

    private static let sentenceEdgePunct: Set<Character> = [
        ".", ",", "!", "?", ";", ":", "(", ")", "[", "]", "{", "}",
        "\"", "'", "\u{201C}", "\u{201D}", "\u{2018}", "\u{2019}",
        "\u{00AB}", "\u{00BB}", "\u{2026}", "\u{2014}", "\u{2013}",
    ]

    private static let closingPunctChars: Set<Character> = [
        ".", ",", "!", "?", ";", ":", ")", "]", "}", "\u{201D}", "\u{2019}",
    ]

    /// Normalize a word for cross-window equality: fold case and trim only
    /// outer sentence-edge punctuation while keeping leading decimals (`.5`),
    /// internal separators (`3.5`, `1/5`, `don't`), currency/units (`10%`, `$5`).
    private static func normalizeWordCore(_ text: String) -> String {
        guard text.unicodeScalars.contains(where: { CharacterSet.alphanumerics.contains($0) }) else {
            return ""
        }
        let chars = Array(text)
        var start = 0
        var end = chars.count
        while start < end {
            let ch = chars[start]
            if ch == ".", start + 1 < end, chars[start + 1].isASCII && chars[start + 1].isNumber {
                break
            }
            if sentenceEdgePunct.contains(ch) {
                start += 1
            } else {
                break
            }
        }
        while end > start && sentenceEdgePunct.contains(chars[end - 1]) {
            end -= 1
        }
        return String(chars[start..<end]).lowercased()
    }

    private static func hasTrailingSentencePunct(_ text: String) -> Bool {
        guard let last = text.last else { return false }
        return closingPunctChars.contains(last)
    }

    private static func trailingPunctTokens(
        of word: StreamWord,
        vocabulary: [Int: String]
    ) -> [TokenEmission] {
        var result: [TokenEmission] = []
        for token in word.tokens.reversed() {
            let piece = vocabulary[token.token] ?? ""
            guard !piece.isEmpty,
                !isWordStartPiece(piece),
                piece.allSatisfy({ closingPunctChars.contains($0) })
            else {
                break
            }
            result.append(token)
        }
        return result.reversed()
    }

    private static func groupTokensIntoWords(
        _ tokens: [TokenEmission],
        wordStartTokenIds: Set<Int>?,
        vocabulary: [Int: String],
        caseVariantIds: [Int: Int]?
    ) -> [StreamWord] {
        guard !tokens.isEmpty else { return [] }

        func startsWord(_ id: Int) -> Bool {
            if let starts = wordStartTokenIds {
                return starts.contains(id)
            }
            if let piece = vocabulary[id] {
                return isWordStartPiece(piece)
            }
            return true
        }

        var rawGroups: [(tokens: [TokenEmission], explicit: Bool)] = []
        for token in tokens {
            let explicit = startsWord(token.token)
            if rawGroups.isEmpty || explicit {
                rawGroups.append((tokens: [token], explicit: explicit))
            } else {
                rawGroups[rawGroups.count - 1].tokens.append(token)
            }
        }

        return rawGroups.map { group in
            let text: String
            let core: String
            if !vocabulary.isEmpty {
                var s = ""
                for tok in group.tokens {
                    var p = vocabulary[tok.token] ?? ""
                    if p.hasPrefix("\u{2581}") || p.hasPrefix(" ") {
                        p.removeFirst()
                    }
                    s += p
                }
                text = s
                core = normalizeWordCore(s)
            } else {
                let ids = group.tokens.map { tok -> Int in
                    caseVariantIds?[tok.token] ?? tok.token
                }
                text = ids.map(String.init).joined(separator: "_")
                core = text
            }
            let startFrame = group.tokens.first!.frame
            let endFrame = (group.tokens.map(\.frame).max() ?? startFrame) + 1
            return StreamWord(
                tokens: group.tokens,
                text: text,
                core: core,
                startsExplicitly: group.explicit,
                isPunctOnly: core.isEmpty,
                startFrame: startFrame,
                endFrame: endFrame
            )
        }
    }

    static func mergeChunks(
        _ left: [TokenEmission],
        _ right: [TokenEmission],
        frameDuration: Double,
        overlapSeconds: Double,
        wordStartTokenIds: Set<Int>?,
        caseVariantIds: [Int: Int]?,
        vocabulary: [Int: String] = [:],
        overlapStartFrame: Int? = nil
    ) -> [TokenEmission] {
        if left.isEmpty { return right }
        if right.isEmpty { return left }

        let overlapFrames = max(Int((overlapSeconds / frameDuration).rounded()), 1)
        let halfOverlapFrames = max(overlapFrames / 2, 1)

        var leftWords = groupTokensIntoWords(
            left,
            wordStartTokenIds: wordStartTokenIds,
            vocabulary: vocabulary,
            caseVariantIds: caseVariantIds
        )
        var rightWords = groupTokensIntoWords(
            right,
            wordStartTokenIds: wordStartTokenIds,
            vocabulary: vocabulary,
            caseVariantIds: caseVariantIds
        )

        guard !leftWords.isEmpty else { return right }
        guard !rightWords.isEmpty else { return left }

        // Handle a right stream that begins mid-word (no explicit word-start
        // marker):
        // - If it is pure closing punctuation (`.` / `,`), attach it cleanly to
        //   left's last word only when left lacks punctuation.
        // - If it is a lexical continuation fragment (`alked` / `ed`), drop it
        //   so we never splice competing stems (`walkinged`).
        var leadingRightPunct: StreamWord? = nil
        if let firstRight = rightWords.first, !firstRight.startsExplicitly {
            if firstRight.isPunctOnly {
                leadingRightPunct = rightWords.removeFirst()
            } else {
                rightWords.removeFirst()
            }
        }

        if rightWords.isEmpty {
            if let punct = leadingRightPunct,
                !leftWords.isEmpty,
                !hasTrailingSentencePunct(leftWords[leftWords.count - 1].text)
            {
                leftWords[leftWords.count - 1].tokens.append(contentsOf: punct.tokens)
            }
            return leftWords.flatMap(\.tokens)
        }

        let leftWindowEndFrame = leftWords.last!.endFrame
        let rightWindowStartFrame = rightWords.first!.startFrame

        // Exact 1-frame boundary tolerance: `left.last.frame = 179` gives
        // `leftWindowEndFrame = 180`; right starting at `180` enters overlap
        // checking (`180 < 180` is false), while right starting at `181`
        // (`180 < 181` is true) is disjoint and concatenates cleanly.
        if leftWindowEndFrame < rightWindowStartFrame {
            if let punct = leadingRightPunct,
                !hasTrailingSentencePunct(leftWords[leftWords.count - 1].text)
            {
                leftWords[leftWords.count - 1].tokens.append(contentsOf: punct.tokens)
            }
            return leftWords.flatMap(\.tokens) + rightWords.flatMap(\.tokens)
        }

        // Build overlap word slices bounded by actual chunk overlap.
        let minLeftFrame: Int
        if let overlapStartFrame {
            minLeftFrame = min(overlapStartFrame, rightWindowStartFrame) - 1
        } else {
            minLeftFrame = rightWindowStartFrame - overlapFrames - 1
        }
        let maxRightFrame = leftWindowEndFrame + overlapFrames + 1

        let overlapLeft: [IndexedWord] = leftWords.enumerated().compactMap { idx, word in
            guard word.endFrame > minLeftFrame else { return nil }
            return IndexedWord(wordIndex: idx, word: word)
        }
        let overlapRight: [IndexedWord] = rightWords.enumerated().compactMap { idx, word in
            guard word.startFrame < maxRightFrame else { return nil }
            return IndexedWord(wordIndex: idx, word: word)
        }

        func wordsMatch(_ l: IndexedWord, _ r: IndexedWord) -> Bool {
            guard !l.word.isPunctOnly, !r.word.isPunctOnly else { return false }
            guard l.word.core == r.word.core else { return false }
            return abs(l.word.startFrame - r.word.startFrame) < halfOverlapFrames
        }

        let contiguous = findContiguousWordMatches(
            left: overlapLeft, right: overlapRight, matcher: wordsMatch)
        let lcs = findWordLCS(left: overlapLeft, right: overlapRight, matcher: wordsMatch)

        let chosenMatches: [(Int, Int)]
        if lcs.count > contiguous.count {
            chosenMatches = lcs
        } else {
            chosenMatches = contiguous
        }

        var mergedWords: [MergedWord]
        if !chosenMatches.isEmpty {
            mergedWords = mergeUsingWordMatches(
                matches: chosenMatches,
                overlapLeft: overlapLeft,
                overlapRight: overlapRight,
                leftWords: leftWords,
                rightWords: rightWords,
                leftWindowEndFrame: leftWindowEndFrame,
                rightWindowStartFrame: rightWindowStartFrame,
                vocabulary: vocabulary
            )
        } else {
            mergedWords = reconcileWordSpans(
                leftSpan: leftWords,
                rightSpan: rightWords,
                leftWindowEndFrame: leftWindowEndFrame,
                rightWindowStartFrame: rightWindowStartFrame
            )
        }

        // Collapse ONLY an unmatched cross-window case-variant duplicate pair
        // (`fromLeft && !fromRight` immediately followed by `!fromLeft && fromRight`)
        // within the actual overlap window. Pairs where both occurrences
        // already existed in one source stream (e.g. `No, no`) are NEVER touched.
        mergedWords = collapseUnmatchedSeamCaseDuplicate(
            mergedWords,
            overlapFrames: overlapFrames
        )

        let flat = mergedWords.flatMap { $0.word.tokens }
        return flat.isEmpty ? left : flat
    }

    private static func findContiguousWordMatches(
        left: [IndexedWord],
        right: [IndexedWord],
        matcher: (IndexedWord, IndexedWord) -> Bool
    ) -> [(Int, Int)] {
        var best: [(Int, Int)] = []
        var bestFrameDist = Int.max
        var bestLeftEnd = -1
        var bestRightStart = Int.max

        for i in 0..<left.count {
            for j in 0..<right.count where matcher(left[i], right[j]) {
                var current: [(Int, Int)] = []
                var frameDist = 0
                var k = i
                var l = j
                while k < left.count, l < right.count, matcher(left[k], right[l]) {
                    current.append((k, l))
                    frameDist += abs(left[k].word.startFrame - right[l].word.startFrame)
                    k += 1
                    l += 1
                }
                let leftEnd = left[k - 1].wordIndex
                let rightStart = right[j].wordIndex
                let better: Bool
                if current.count != best.count {
                    better = current.count > best.count
                } else if frameDist != bestFrameDist {
                    better = frameDist < bestFrameDist
                } else if leftEnd != bestLeftEnd {
                    better = leftEnd > bestLeftEnd
                } else {
                    better = rightStart < bestRightStart
                }
                if better {
                    best = current
                    bestFrameDist = frameDist
                    bestLeftEnd = leftEnd
                    bestRightStart = rightStart
                }
            }
        }
        return best
    }

    private static func findWordLCS(
        left: [IndexedWord],
        right: [IndexedWord],
        matcher: (IndexedWord, IndexedWord) -> Bool
    ) -> [(Int, Int)] {
        let m = left.count
        let n = right.count
        guard m > 0, n > 0 else { return [] }

        // DP maximizing matched word count, breaking ties by minimizing total
        // frame distance so repeated words align to the same temporal occurrence.
        var dpLen = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        var dpDist = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)

        for i in 1...m {
            for j in 1...n {
                // Option 1: skip left[i-1]
                var bestLen = dpLen[i - 1][j]
                var bestDist = dpDist[i - 1][j]
                // Option 2: skip right[j-1]
                if dpLen[i][j - 1] > bestLen
                    || (dpLen[i][j - 1] == bestLen && dpDist[i][j - 1] < bestDist)
                {
                    bestLen = dpLen[i][j - 1]
                    bestDist = dpDist[i][j - 1]
                }
                // Option 3: match (i-1, j-1)
                if matcher(left[i - 1], right[j - 1]) {
                    let candLen = dpLen[i - 1][j - 1] + 1
                    let candDist =
                        dpDist[i - 1][j - 1]
                        + abs(left[i - 1].word.startFrame - right[j - 1].word.startFrame)
                    if candLen > bestLen || (candLen == bestLen && candDist <= bestDist) {
                        bestLen = candLen
                        bestDist = candDist
                    }
                }
                dpLen[i][j] = bestLen
                dpDist[i][j] = bestDist
            }
        }

        var pairs: [(Int, Int)] = []
        var i = m
        var j = n
        while i > 0 && j > 0 {
            if matcher(left[i - 1], right[j - 1]) {
                let candLen = dpLen[i - 1][j - 1] + 1
                let candDist =
                    dpDist[i - 1][j - 1]
                    + abs(left[i - 1].word.startFrame - right[j - 1].word.startFrame)
                if dpLen[i][j] == candLen && dpDist[i][j] == candDist {
                    pairs.append((i - 1, j - 1))
                    i -= 1
                    j -= 1
                    continue
                }
            }
            if dpLen[i - 1][j] > dpLen[i][j - 1]
                || (dpLen[i - 1][j] == dpLen[i][j - 1] && dpDist[i - 1][j] <= dpDist[i][j - 1])
            {
                i -= 1
            } else {
                j -= 1
            }
        }
        return pairs.reversed()
    }

    /// Reconcile an unanchored region containing `leftSpan` and `rightSpan`
    /// word-by-word using half-open frame intervals `[startFrame, endFrame)`:
    /// - Disjoint words (`a.endFrame <= b.startFrame`) are ALL preserved in
    ///   chronological order (never dropping an uncontested neighbor word).
    /// - Contested overlapping intervals (`a.startFrame < b.endFrame &&
    ///   b.startFrame < a.endFrame`) are resolved as whole alternatives,
    ///   picking the side farther from its source window's truncation edge
    ///   (completely independent of BPE subword token counts).
    private static func reconcileWordSpans(
        leftSpan: [StreamWord],
        rightSpan: [StreamWord],
        leftWindowEndFrame: Int,
        rightWindowStartFrame: Int
    ) -> [MergedWord] {
        if leftSpan.isEmpty {
            return rightSpan.map { MergedWord(word: $0, fromLeft: false, fromRight: true) }
        }
        if rightSpan.isEmpty {
            return leftSpan.map { MergedWord(word: $0, fromLeft: true, fromRight: false) }
        }

        // Partition into connected overlapping components across the two sorted
        // word spans using half-open intervals [startFrame, endFrame).
        var result: [MergedWord] = []
        var li = 0
        var ri = 0

        while li < leftSpan.count && ri < rightSpan.count {
            let lw = leftSpan[li]
            let rw = rightSpan[ri]
            if lw.endFrame <= rw.startFrame {
                result.append(MergedWord(word: lw, fromLeft: true, fromRight: false))
                li += 1
            } else if rw.endFrame <= lw.startFrame {
                result.append(MergedWord(word: rw, fromLeft: false, fromRight: true))
                ri += 1
            } else {
                // Collect the minimal overlapping cluster from both sides.
                var clusterL: [StreamWord] = [lw]
                var clusterR: [StreamWord] = [rw]
                var clusterEnd = max(lw.endFrame, rw.endFrame)
                li += 1
                ri += 1
                while true {
                    var grew = false
                    while li < leftSpan.count && leftSpan[li].startFrame < clusterEnd {
                        clusterEnd = max(clusterEnd, leftSpan[li].endFrame)
                        clusterL.append(leftSpan[li])
                        li += 1
                        grew = true
                    }
                    while ri < rightSpan.count && rightSpan[ri].startFrame < clusterEnd {
                        clusterEnd = max(clusterEnd, rightSpan[ri].endFrame)
                        clusterR.append(rightSpan[ri])
                        ri += 1
                        grew = true
                    }
                    if !grew { break }
                }

                // Choose the cluster farther from its window's truncation edge
                // (never by raw BPE token count). Multiply by 2 to avoid integer
                // division truncation bias.
                let leftMargin2 =
                    2 * leftWindowEndFrame - (clusterL.first!.startFrame + clusterL.last!.endFrame)
                let rightMargin2 =
                    (clusterR.first!.startFrame + clusterR.last!.endFrame)
                    - 2 * rightWindowStartFrame
                if rightMargin2 > leftMargin2 {
                    for w in clusterR {
                        result.append(MergedWord(word: w, fromLeft: false, fromRight: true))
                    }
                } else {
                    for w in clusterL {
                        result.append(MergedWord(word: w, fromLeft: true, fromRight: false))
                    }
                }
            }
        }
        while li < leftSpan.count {
            result.append(MergedWord(word: leftSpan[li], fromLeft: true, fromRight: false))
            li += 1
        }
        while ri < rightSpan.count {
            result.append(MergedWord(word: rightSpan[ri], fromLeft: false, fromRight: true))
            ri += 1
        }
        return result
    }

    private static func mergeUsingWordMatches(
        matches: [(Int, Int)],
        overlapLeft: [IndexedWord],
        overlapRight: [IndexedWord],
        leftWords: [StreamWord],
        rightWords: [StreamWord],
        leftWindowEndFrame: Int,
        rightWindowStartFrame: Int,
        vocabulary: [Int: String]
    ) -> [MergedWord] {
        let leftIndices = matches.map { overlapLeft[$0.0].wordIndex }
        let rightIndices = matches.map { overlapRight[$0.1].wordIndex }
        var result: [MergedWord] = []

        // 1. Prefix before first anchor: reconcile left[..<firstLeft] and right[..<firstRight].
        if let firstLeft = leftIndices.first, let firstRight = rightIndices.first {
            let leftPrefix = Array(leftWords[..<firstLeft])
            let rightPrefix = Array(rightWords[..<firstRight])
            result.append(
                contentsOf: reconcileWordSpans(
                    leftSpan: leftPrefix,
                    rightSpan: rightPrefix,
                    leftWindowEndFrame: leftWindowEndFrame,
                    rightWindowStartFrame: rightWindowStartFrame
                )
            )
        }

        // 2. Anchored words + per-word interval reconciliation for gaps between anchors.
        for idx in 0..<matches.count {
            let li = leftIndices[idx]
            let ri = rightIndices[idx]
            var anchorWord = leftWords[li]
            let rightWord = rightWords[ri]
            let isLastLeftWord = (li == leftWords.count - 1)
            // When left ended bare right at the cut (no trailing punctuation)
            // and right attached terminal punctuation on that same word (e.g.
            // `"we can"` + `"we can. Go"`), adopt right's punctuation without
            // doubling existing punctuation (`"weekend."` keeps `"."`).
            if isLastLeftWord
                && !hasTrailingSentencePunct(anchorWord.text)
                && hasTrailingSentencePunct(rightWord.text)
            {
                let punctToks = trailingPunctTokens(of: rightWord, vocabulary: vocabulary)
                if !punctToks.isEmpty {
                    anchorWord.tokens.append(contentsOf: punctToks)
                }
            }
            result.append(MergedWord(word: anchorWord, fromLeft: true, fromRight: true))

            guard idx < matches.count - 1 else { continue }
            let nextLi = leftIndices[idx + 1]
            let nextRi = rightIndices[idx + 1]
            let gapLeft = nextLi > li + 1 ? Array(leftWords[(li + 1)..<nextLi]) : []
            let gapRight = nextRi > ri + 1 ? Array(rightWords[(ri + 1)..<nextRi]) : []
            result.append(
                contentsOf: reconcileWordSpans(
                    leftSpan: gapLeft,
                    rightSpan: gapRight,
                    leftWindowEndFrame: leftWindowEndFrame,
                    rightWindowStartFrame: rightWindowStartFrame
                )
            )
        }

        // 3. Suffix after last anchor: reconcile left[(lastLeft+1)...] and right[(lastRight+1)...].
        if let lastLeft = leftIndices.last, let lastRight = rightIndices.last {
            let leftSuffix = lastLeft + 1 < leftWords.count ? Array(leftWords[(lastLeft + 1)...]) : []
            let rightSuffix =
                lastRight + 1 < rightWords.count ? Array(rightWords[(lastRight + 1)...]) : []
            result.append(
                contentsOf: reconcileWordSpans(
                    leftSpan: leftSuffix,
                    rightSpan: rightSuffix,
                    leftWindowEndFrame: leftWindowEndFrame,
                    rightWindowStartFrame: rightWindowStartFrame
                )
            )
        }

        return result
    }

    /// Collapse an adjacent case-variant duplicate ONLY when `prev` came
    /// exclusively from `left` (`!prev.fromRight`) and `curr` came exclusively
    /// from `right` (`!curr.fromLeft`), within `overlapFrames`. Two words that
    /// already existed in the same source window (like `"No, no"` in `right` or
    /// `"Very, very"` in `left`) are NEVER collapsed.
    private static func collapseUnmatchedSeamCaseDuplicate(
        _ words: [MergedWord],
        overlapFrames: Int
    ) -> [MergedWord] {
        guard words.count > 1 else { return words }
        var out: [MergedWord] = []
        out.reserveCapacity(words.count)
        for curr in words {
            if let prev = out.last,
                prev.fromLeft && !prev.fromRight,
                !curr.fromLeft && curr.fromRight,
                !prev.word.isPunctOnly && !curr.word.isPunctOnly,
                prev.word.core == curr.word.core,
                prev.word.text != curr.word.text,
                curr.word.core.first?.isLetter == true,
                !(prev.word.text.last.map({ ".?!:".contains($0) }) ?? false),
                curr.word.startFrame - prev.word.startFrame <= overlapFrames,
                curr.word.startFrame - prev.word.startFrame >= -2
            {
                let currIsLower = curr.word.text.trimmingCharacters(in: .punctuationCharacters)
                    == curr.word.core
                let prevIsLower = prev.word.text.trimmingCharacters(in: .punctuationCharacters)
                    == prev.word.core
                if currIsLower && !prevIsLower {
                    out[out.count - 1] = curr
                }
                continue
            }
            out.append(curr)
        }
        return out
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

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
    private let lexicalTokenIds: Set<Int>?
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
        self.lexicalTokenIds = Self.makeLexicalTokenIds(vocabulary: tokenizer.vocabulary)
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
                    lexicalTokenIds: lexicalTokenIds,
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

    // MARK: - Overlap merge & timings

    private struct IndexedToken {
        let index: Int
        let token: TokenEmission
        let start: Double
        let end: Double
    }

    private struct TokenWord {
        var tokens: [TokenEmission]
        var startFrame: Int
        var endFrame: Int
    }

    /// Tokens that explicitly open a new word (`▁` or leading space).
    /// Punctuation and symbols without a word-start marker (such as `.` inside
    /// `3.5` or `/` inside `1/5`) are NOT word starts, preventing splits inside
    /// decimals, dates, and identifiers.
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

    /// Tokens that carry at least one alphanumeric scalar. Pure punctuation or
    /// bare word-start markers cannot serve as sole anchor evidence across a
    /// window seam.
    static func makeLexicalTokenIds(vocabulary: [Int: String]) -> Set<Int>? {
        guard !vocabulary.isEmpty else { return nil }
        var ids = Set<Int>()
        for (id, piece) in vocabulary where isLexicalPiece(piece) {
            ids.insert(id)
        }
        return ids
    }

    static func isLexicalPiece(_ piece: String) -> Bool {
        piece.unicodeScalars.contains { CharacterSet.alphanumerics.contains($0) }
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

    static func mergeChunks(
        _ left: [TokenEmission],
        _ right: [TokenEmission],
        frameDuration: Double,
        overlapSeconds: Double,
        wordStartTokenIds: Set<Int>?,
        lexicalTokenIds: Set<Int>? = nil,
        caseVariantIds: [Int: Int]?,
        vocabulary: [Int: String] = [:],
        overlapStartFrame: Int? = nil
    ) -> [TokenEmission] {
        if left.isEmpty { return right }
        if right.isEmpty { return left }

        let overlapFrames = max(Int((overlapSeconds / frameDuration).rounded()), 1)
        let halfOverlap = overlapSeconds / 2.0
        func startTime(_ t: TokenEmission) -> Double { Double(t.frame) * frameDuration }
        func isLexical(_ id: Int) -> Bool {
            guard let lex = lexicalTokenIds else { return true }
            return lex.contains(id)
        }

        let leftEndFrame = left.last!.frame + 1
        let rightStartFrame = right.first!.frame

        // Allow 1 frame of boundary tolerance before treating the join as
        // empty, so a word emitted at frame 179 on the left and 180 on the
        // right still gets deduplicated.
        if leftEndFrame + 1 < rightStartFrame {
            return left + right
        }

        let minLeftStartFrame: Int
        if let overlapStartFrame {
            minLeftStartFrame = min(overlapStartFrame, rightStartFrame) - 2
        } else {
            minLeftStartFrame = rightStartFrame - overlapFrames - 1
        }
        let maxRightStartFrame = leftEndFrame + overlapFrames + 1

        let overlapLeft: [IndexedToken] = left.enumerated().compactMap { offset, token in
            guard token.frame + 1 > minLeftStartFrame else { return nil }
            let s = startTime(token)
            return IndexedToken(index: offset, token: token, start: s, end: s + frameDuration)
        }
        let overlapRight: [IndexedToken] = right.enumerated().compactMap { offset, token in
            guard token.frame < maxRightStartFrame else { return nil }
            let s = startTime(token)
            return IndexedToken(index: offset, token: token, start: s, end: s + frameDuration)
        }

        guard !overlapLeft.isEmpty, !overlapRight.isEmpty else {
            return mergeByMidpoint(
                left: left, right: right, leftEndFrame: leftEndFrame,
                rightStartFrame: rightStartFrame, wordStartTokenIds: wordStartTokenIds,
                vocabulary: vocabulary, overlapFrames: overlapFrames
            )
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

        let contiguous = findContiguousMatches(
            left: overlapLeft, right: overlapRight, matcher: matches, isLexical: isLexical)

        // Single-word boundary match when overlap contains only 1 token on
        // either side (e.g. frame 179 vs 180 boundary duplicate).
        if overlapLeft.count < 2 || overlapRight.count < 2 {
            if let pair = contiguous.first, contiguous.count == 1 {
                let li = overlapLeft[pair.0].index
                let ri = overlapRight[pair.1].index
                let frameGap = abs(left[li].frame - right[ri].frame)
                if li == left.count - 1 && ri == 0 && frameGap <= 2 {
                    return mergeUsingMatches(
                        matches: contiguous,
                        overlapLeft: overlapLeft,
                        overlapRight: overlapRight,
                        left: left,
                        right: right,
                        wordStartTokenIds: wordStartTokenIds,
                        vocabulary: vocabulary,
                        overlapFrames: overlapFrames
                    )
                }
            }
            return mergeByMidpoint(
                left: left, right: right, leftEndFrame: leftEndFrame,
                rightStartFrame: rightStartFrame, wordStartTokenIds: wordStartTokenIds,
                vocabulary: vocabulary, overlapFrames: overlapFrames
            )
        }

        let minimumPairs = max(overlapLeft.count / 2, 1)
        if contiguous.count >= minimumPairs {
            return mergeUsingMatches(
                matches: contiguous,
                overlapLeft: overlapLeft,
                overlapRight: overlapRight,
                left: left,
                right: right,
                wordStartTokenIds: wordStartTokenIds,
                vocabulary: vocabulary,
                overlapFrames: overlapFrames
            )
        }

        let lcs = findLCS(left: overlapLeft, right: overlapRight, matcher: matches)
        let lcsHasLexical = lcs.contains { isLexical(overlapLeft[$0.0].token.token) }
        guard !lcs.isEmpty, lcsHasLexical else {
            return mergeByMidpoint(
                left: left, right: right, leftEndFrame: leftEndFrame,
                rightStartFrame: rightStartFrame, wordStartTokenIds: wordStartTokenIds,
                vocabulary: vocabulary, overlapFrames: overlapFrames
            )
        }
        return mergeUsingMatches(
            matches: lcs,
            overlapLeft: overlapLeft,
            overlapRight: overlapRight,
            left: left,
            right: right,
            wordStartTokenIds: wordStartTokenIds,
            vocabulary: vocabulary,
            overlapFrames: overlapFrames
        )
    }

    private static func findContiguousMatches(
        left: [IndexedToken],
        right: [IndexedToken],
        matcher: (IndexedToken, IndexedToken) -> Bool,
        isLexical: (Int) -> Bool
    ) -> [(Int, Int)] {
        var best: [(Int, Int)] = []
        var bestFrameDist = Int.max
        var bestLeftEnd = -1
        var bestRightStart = Int.max

        for i in 0..<left.count {
            for j in 0..<right.count where matcher(left[i], right[j]) {
                var current: [(Int, Int)] = []
                var frameDist = 0
                var hasLexical = false
                var k = i
                var l = j
                while k < left.count, l < right.count, matcher(left[k], right[l]) {
                    current.append((k, l))
                    frameDist += abs(left[k].token.frame - right[l].token.frame)
                    if isLexical(left[k].token.token) { hasLexical = true }
                    k += 1
                    l += 1
                }
                guard hasLexical else { continue }
                let leftEnd = left[k - 1].index
                let rightStart = right[j].index
                let better: Bool
                if current.count != best.count {
                    better = current.count > best.count
                } else if frameDist != bestFrameDist {
                    // Prefer the occurrence whose frames align most closely in time.
                    better = frameDist < bestFrameDist
                } else if leftEnd != bestLeftEnd {
                    // Prefer the occurrence closest to the left cut.
                    better = leftEnd > bestLeftEnd
                } else {
                    // Prefer the occurrence closest to the right start.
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

    private static func groupIntoWords(
        _ tokens: [TokenEmission],
        wordStartTokenIds: Set<Int>?
    ) -> [TokenWord] {
        var words: [TokenWord] = []
        for token in tokens {
            let startsNew =
                words.isEmpty
                || (wordStartTokenIds?.contains(token.token) ?? true)
            if startsNew {
                words.append(
                    TokenWord(tokens: [token], startFrame: token.frame, endFrame: token.frame + 1)
                )
            } else {
                words[words.count - 1].tokens.append(token)
                words[words.count - 1].endFrame = max(
                    words[words.count - 1].endFrame, token.frame + 1)
            }
        }
        return words
    }

    /// Word-level resolution for a gap between two aligned anchors: preserves
    /// disjoint words in order, and for overlapping alternatives picks the
    /// reading farther from its source window's edge regardless of BPE split.
    private static func resolveGap(
        gapLeft: [TokenEmission],
        gapRight: [TokenEmission],
        leftWindowEndFrame: Int,
        rightWindowStartFrame: Int,
        wordStartTokenIds: Set<Int>?
    ) -> [TokenEmission] {
        if gapLeft.isEmpty { return gapRight }
        if gapRight.isEmpty { return gapLeft }

        let leftWords = groupIntoWords(gapLeft, wordStartTokenIds: wordStartTokenIds)
        let rightWords = groupIntoWords(gapRight, wordStartTokenIds: wordStartTokenIds)
        guard let lwFirst = leftWords.first, let lwLast = leftWords.last,
            let rwFirst = rightWords.first, let rwLast = rightWords.last
        else {
            return gapLeft + gapRight
        }

        // Completely disjoint spans in time: preserve both in time order.
        if lwLast.endFrame <= rwFirst.startFrame {
            return gapLeft + gapRight
        }
        if rwLast.endFrame <= lwFirst.startFrame {
            return gapRight + gapLeft
        }

        // Overlapping alternatives: choose by word-level margin from each
        // window's truncation edge (never by raw BPE token count).
        let leftMid = (lwFirst.startFrame + lwLast.endFrame) / 2
        let rightMid = (rwFirst.startFrame + rwLast.endFrame) / 2
        let leftMargin = leftWindowEndFrame - leftMid
        let rightMargin = rightMid - rightWindowStartFrame
        if rightMargin > leftMargin {
            return gapRight
        }
        return gapLeft
    }

    private static func mergeUsingMatches(
        matches: [(Int, Int)],
        overlapLeft: [IndexedToken],
        overlapRight: [IndexedToken],
        left: [TokenEmission],
        right: [TokenEmission],
        wordStartTokenIds: Set<Int>?,
        vocabulary: [Int: String],
        overlapFrames: Int
    ) -> [TokenEmission] {
        let leftIndices = matches.map { overlapLeft[$0.0].index }
        let rightIndices = matches.map { overlapRight[$0.1].index }
        let leftEndFrame = left.last!.frame + 1
        let rightStartFrame = right.first!.frame
        var leftSide: [TokenEmission] = []

        // 1. Prefix before first match: keep left's prefix, plus any complete
        //    unmatched right-prefix words strictly between left's prefix and
        //    the first anchor.
        if let firstLeft = leftIndices.first, let firstRight = rightIndices.first {
            if firstLeft > 0 {
                leftSide.append(contentsOf: left[..<firstLeft])
            }
            if firstRight > 0 {
                let leftPrefixEnd = leftSide.last.map { $0.frame + 1 } ?? Int.min
                let anchorFrame = left[firstLeft].frame
                let rightPrefixWords = groupIntoWords(
                    Array(right[..<firstRight]), wordStartTokenIds: wordStartTokenIds)
                for word in rightPrefixWords {
                    let startsClean =
                        wordStartTokenIds?.contains(word.tokens[0].token) ?? true
                    if startsClean && word.startFrame > leftPrefixEnd + 1
                        && word.endFrame <= anchorFrame
                    {
                        leftSide.append(contentsOf: word.tokens)
                    }
                }
            }
        }

        // 2. Aligned anchors and word-level gaps between them.
        for idx in 0..<matches.count {
            let li = leftIndices[idx]
            let ri = rightIndices[idx]
            leftSide.append(left[li])
            guard idx < matches.count - 1 else { continue }
            let nextLi = leftIndices[idx + 1]
            let nextRi = rightIndices[idx + 1]
            let gapLeft = nextLi > li + 1 ? Array(left[(li + 1)..<nextLi]) : []
            let gapRight = nextRi > ri + 1 ? Array(right[(ri + 1)..<nextRi]) : []
            leftSide.append(
                contentsOf: resolveGap(
                    gapLeft: gapLeft,
                    gapRight: gapRight,
                    leftWindowEndFrame: leftEndFrame,
                    rightWindowStartFrame: rightStartFrame,
                    wordStartTokenIds: wordStartTokenIds
                )
            )
        }

        // 3. Suffix after last match: reconcile mid-word splits cleanly (never
        //    appending competing stems like "walking"+"alked"->"walkinged") and
        //    keep disjoint unmatched trailing words from left.
        var rightSide: [TokenEmission] = []
        guard let lastLeft = leftIndices.last, let lastRight = rightIndices.last else {
            return leftSide
        }

        let leftSuffix = lastLeft + 1 < left.count ? Array(left[(lastLeft + 1)...]) : []
        let rightTail = lastRight + 1 < right.count ? Array(right[(lastRight + 1)...]) : []

        if let wordStarts = wordStartTokenIds,
            let firstTail = rightTail.first,
            !wordStarts.contains(firstTail.token)
        {
            if let wordStart = wordInitialIndex(in: right, endingAt: lastRight, wordStartIds: wordStarts),
                popSeamWord(from: &leftSide, wordStartIds: wordStarts)
            {
                rightSide.append(contentsOf: right[wordStart...])
            } else {
                // Right began mid-word with no preceding word boundary: finish
                // left's word once, then resume right ONLY at its next genuine
                // word boundary (dropping the competing mid-word suffix).
                var leftCursor = 0
                while leftCursor < leftSuffix.count,
                    !wordStarts.contains(leftSuffix[leftCursor].token)
                {
                    leftSide.append(leftSuffix[leftCursor])
                    leftCursor += 1
                }
                let remainingLeft = Array(leftSuffix[leftCursor...])
                if let resume = rightTail.firstIndex(where: { wordStarts.contains($0.token) }) {
                    let resumedRight = Array(rightTail[resume...])
                    appendDisjointLeftSuffix(
                        remainingLeft,
                        before: resumedRight,
                        wordStartTokenIds: wordStartTokenIds,
                        into: &leftSide
                    )
                    rightSide.append(contentsOf: resumedRight)
                } else {
                    leftSide.append(contentsOf: remainingLeft)
                }
            }
        } else {
            // Right starts on a word boundary (or is empty). Preserve any
            // mid-word continuation on left (unless right already supplies the
            // same trailing punctuation), plus any complete trailing words of
            // left strictly before right's first word.
            var leftCursor = 0
            if let wordStarts = wordStartTokenIds {
                while leftCursor < leftSuffix.count,
                    !wordStarts.contains(leftSuffix[leftCursor].token)
                {
                    if rightTail.first?.token != leftSuffix[leftCursor].token {
                        leftSide.append(leftSuffix[leftCursor])
                    }
                    leftCursor += 1
                }
            }
            let remainingLeft = Array(leftSuffix[leftCursor...])
            appendDisjointLeftSuffix(
                remainingLeft,
                before: rightTail,
                wordStartTokenIds: wordStartTokenIds,
                into: &leftSide
            )
            rightSide.append(contentsOf: rightTail)
        }

        return joinWithSeamOnlyDedup(
            left: leftSide,
            right: rightSide,
            vocabulary: vocabulary,
            overlapFrames: overlapFrames
        )
    }

    private static func appendDisjointLeftSuffix(
        _ remainingLeft: [TokenEmission],
        before rightTail: [TokenEmission],
        wordStartTokenIds: Set<Int>?,
        into leftSide: inout [TokenEmission]
    ) {
        guard !remainingLeft.isEmpty else { return }
        guard let rightFirstFrame = rightTail.first?.frame else {
            leftSide.append(contentsOf: remainingLeft)
            return
        }
        let words = groupIntoWords(remainingLeft, wordStartTokenIds: wordStartTokenIds)
        for word in words where word.endFrame < rightFirstFrame {
            leftSide.append(contentsOf: word.tokens)
        }
    }

    private static func wordInitialIndex(
        in stream: [TokenEmission], endingAt anchor: Int, wordStartIds: Set<Int>
    ) -> Int? {
        var index = anchor
        while index >= 0 {
            if wordStartIds.contains(stream[index].token) { return index }
            index -= 1
        }
        return nil
    }

    private static func popSeamWord(
        from result: inout [TokenEmission], wordStartIds: Set<Int>
    ) -> Bool {
        var cursor = result.count - 1
        while cursor >= 0 {
            if wordStartIds.contains(result[cursor].token) {
                result.removeLast(result.count - cursor)
                return true
            }
            cursor -= 1
        }
        return false
    }

    /// Word-level midpoint fallback when no lexical anchor exists in the
    /// overlap. Keeps complete words (never splitting decimals/dates on `.` or
    /// `/`), preserves uncovered words in the midpoint gap, and never returns
    /// an empty stream for non-empty inputs.
    private static func mergeByMidpoint(
        left: [TokenEmission],
        right: [TokenEmission],
        leftEndFrame: Int,
        rightStartFrame: Int,
        wordStartTokenIds: Set<Int>?,
        vocabulary: [Int: String],
        overlapFrames: Int
    ) -> [TokenEmission] {
        let leftWords = groupIntoWords(left, wordStartTokenIds: wordStartTokenIds)
        let rightWords = groupIntoWords(right, wordStartTokenIds: wordStartTokenIds)
        let cutoffFrame = Double(leftEndFrame + rightStartFrame) / 2.0

        var keptLeft: [TokenWord] = []
        var droppedLeft: [TokenWord] = []
        for word in leftWords {
            if Double(word.startFrame) < cutoffFrame {
                keptLeft.append(word)
            } else {
                droppedLeft.append(word)
            }
        }

        var keptRight: [TokenWord] = []
        var droppedRight: [TokenWord] = []
        for word in rightWords {
            if Double(word.startFrame) >= cutoffFrame {
                keptRight.append(word)
            } else {
                droppedRight.append(word)
            }
        }

        // Recover uncovered words dropped from both sides around the midpoint
        // (e.g. left "not"@176 and right "go"@174, or single-word left "no"@180
        // vs right "go"@174).
        let keptLeftEnd = keptLeft.last?.endFrame ?? Int.min
        let keptRightStart = keptRight.first?.startFrame ?? Int.max

        let uncoveredLeft = droppedLeft.filter { word in
            word.endFrame <= keptRightStart
                && !keptRight.contains { abs($0.startFrame - word.startFrame) <= 1 }
        }
        let uncoveredRight = droppedRight.filter { word in
            word.startFrame >= keptLeftEnd
                && !keptLeft.contains { abs($0.startFrame - word.startFrame) <= 1 }
        }

        var gapWords: [TokenWord] = []
        if uncoveredLeft.isEmpty {
            gapWords = uncoveredRight
        } else if uncoveredRight.isEmpty {
            gapWords = uncoveredLeft
        } else {
            // Keep disjoint uncovered words in time order; when two uncovered
            // words collide on the same frame (e.g. "3.5" vs "4.6" at frame
            // 175), keep the single complete reading farther from its window edge.
            var remainingRight = uncoveredRight
            for lw in uncoveredLeft {
                if let clashIdx = remainingRight.firstIndex(where: {
                    abs($0.startFrame - lw.startFrame) <= 1
                }) {
                    let rw = remainingRight.remove(at: clashIdx)
                    let leftMargin = leftEndFrame - lw.startFrame
                    let rightMargin = rw.startFrame - rightStartFrame
                    gapWords.append(rightMargin > leftMargin ? rw : lw)
                } else {
                    gapWords.append(lw)
                }
            }
            gapWords.append(contentsOf: remainingRight)
            gapWords.sort { $0.startFrame < $1.startFrame }
        }

        let leftTokens = (keptLeft + gapWords).flatMap(\.tokens)
        let rightTokens = keptRight.flatMap(\.tokens)
        let joined = joinWithSeamOnlyDedup(
            left: leftTokens,
            right: rightTokens,
            vocabulary: vocabulary,
            overlapFrames: overlapFrames
        )
        if !joined.isEmpty {
            return joined
        }
        // Invariant: non-empty inputs must never yield an empty merge.
        return left.isEmpty ? right : left
    }

    /// Deduplicate ONLY the single adjacent word pair straddling the boundary
    /// between `left` and `right` when they are case-only variants within
    /// `overlapFrames`. Intentional repeats inside a single window (such as
    /// `"Very, very good. No, no,"`) are never touched.
    static func joinWithSeamOnlyDedup(
        left: [TokenEmission],
        right: [TokenEmission],
        vocabulary: [Int: String],
        overlapFrames: Int
    ) -> [TokenEmission] {
        guard !left.isEmpty, !right.isEmpty, !vocabulary.isEmpty else {
            return left + right
        }
        func piece(_ id: Int) -> String { vocabulary[id] ?? "" }
        func startsWord(_ id: Int) -> Bool { isWordStartPiece(piece(id)) }

        // Extract the last word of `left`.
        var leftWordStart = left.count - 1
        while leftWordStart > 0 && !startsWord(left[leftWordStart].token) {
            leftWordStart -= 1
        }
        // Extract the first word of `right`.
        var rightWordEnd = 1
        while rightWordEnd < right.count && !startsWord(right[rightWordEnd].token) {
            rightWordEnd += 1
        }

        func wordInfo(_ slice: ArraySlice<TokenEmission>) -> (core: String, endsSentence: Bool, startFrame: Int) {
            var text = ""
            for token in slice {
                var p = piece(token.token)
                if p.hasPrefix("\u{2581}") || p.hasPrefix(" ") { p.removeFirst() }
                text += p
            }
            let strippable = CharacterSet.punctuationCharacters.union(.whitespaces)
            let core = text.trimmingCharacters(in: strippable)
            let endsSentence = text.last.map { ".?!:".contains($0) } ?? false
            return (core, endsSentence, slice.first!.frame)
        }

        let prev = wordInfo(left[leftWordStart...])
        let curr = wordInfo(right[..<rightWordEnd])
        let isCaseVariantDup =
            !prev.core.isEmpty && !curr.core.isEmpty
            && prev.core != curr.core
            && prev.core.lowercased() == curr.core.lowercased()
            && curr.core.first?.isLetter == true
            && !prev.endsSentence
            && curr.startFrame - prev.startFrame <= overlapFrames
            && curr.startFrame - prev.startFrame >= -2

        guard isCaseVariantDup else {
            return left + right
        }

        if curr.core == curr.core.lowercased(), prev.core != prev.core.lowercased() {
            return Array(left[..<leftWordStart]) + right
        } else {
            return left + Array(right[rightWordEnd...])
        }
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

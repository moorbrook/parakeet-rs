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
                let overlapStartFrame = chunkStart / config.frameSamples
                let overlapEndFrame = (chunkStart + overlapSamples) / config.frameSamples
                let hasSubstantialContinuation =
                    !windowTokens.isEmpty
                    && chunkEnd >= chunkStart + overlapSamples + 4 * config.frameSamples
                merged = Self.mergeChunks(
                    merged,
                    windowTokens,
                    frameDuration: Double(config.frameSamples) / Double(config.sampleRate),
                    overlapSeconds: 2.0,
                    wordStartTokenIds: wordStartTokenIds,
                    caseVariantIds: caseVariantIds,
                    vocabulary: tokenizer.vocabulary,
                    overlapStartFrame: overlapStartFrame,
                    overlapEndFrame: overlapEndFrame,
                    isTruncatedLeftChunk: hasSubstantialContinuation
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
    ///
    /// Tracks lexical frame bounds (`lexicalStartFrame..<lexicalEndFrame`)
    /// separately from full bounds including trailing punctuation so a late
    /// `.` emission never makes a word collide with an adjacent spoken word.
    private struct StreamWord {
        var tokens: [TokenEmission]
        var text: String
        var core: String
        let startsExplicitly: Bool
        var isPunctOnly: Bool
        var isClosingPunctOnly: Bool
        let startFrame: Int
        var endFrame: Int          // half-open [startFrame, endFrame) including punct
        let lexicalStartFrame: Int
        let lexicalEndFrame: Int   // half-open [lexicalStartFrame, lexicalEndFrame)

        mutating func refreshMetadata(vocabulary: [Int: String]) {
            if !vocabulary.isEmpty {
                var s = ""
                for tok in tokens {
                    var p = vocabulary[tok.token] ?? ""
                    if p.hasPrefix("\u{2581}") || p.hasPrefix(" ") {
                        p.removeFirst()
                    }
                    s += p
                }
                text = s
                core = NativeUnifiedEngine.normalizeWordCore(s)
                isPunctOnly = core.isEmpty
                isClosingPunctOnly = NativeUnifiedEngine.isPureTrueClosingPunct(s)
            }
            endFrame = (tokens.map(\.frame).max() ?? startFrame) + 1
        }

        mutating func appendPunctTokens(_ extra: [TokenEmission], vocabulary: [Int: String]) {
            guard !extra.isEmpty else { return }
            tokens.append(contentsOf: extra)
            refreshMetadata(vocabulary: vocabulary)
        }

        mutating func replaceTrailingPunctTokens(
            dropCount: Int,
            with extra: [TokenEmission],
            vocabulary: [Int: String]
        ) {
            guard dropCount > 0, dropCount < tokens.count else { return }
            tokens.removeLast(dropCount)
            tokens.append(contentsOf: extra)
            refreshMetadata(vocabulary: vocabulary)
        }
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

    /// True closing sentence punctuation eligible to attach across a seam.
    /// Excludes currency/unit/operator symbols (`$`, `%`, `/`, etc.).
    private static let trueClosingPunctChars: Set<Character> = [
        ".", ",", "!", "?", ";", ":",
    ]

    private static let closingPunctChars: Set<Character> = [
        ".", ",", "!", "?", ";", ":", ")", "]", "}", "\u{201D}", "\u{2019}",
    ]

    private static func isPureTrueClosingPunct(_ text: String) -> Bool {
        !text.isEmpty && text.allSatisfy { trueClosingPunctChars.contains($0) }
    }

    /// Trim outer sentence punctuation while preserving leading dots before
    /// letters or digits (`.5`, `.env`, `.a`) and internal/trailing operators
    /// (`2/`, `10%`, `3.5`).
    private static func trimOuterSentencePunct(_ text: String) -> String {
        let chars = Array(text)
        var start = 0
        var end = chars.count
        while start < end {
            let ch = chars[start]
            if ch == ".", start + 1 < end,
                chars[start + 1].unicodeScalars.allSatisfy({ CharacterSet.alphanumerics.contains($0) })
            {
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
        return String(chars[start..<end])
    }

    /// Normalize a word for cross-window equality: fold case and trim only
    /// outer sentence-edge punctuation while keeping leading decimals/identifiers
    /// (`.5`, `.a`), internal separators (`3.5`, `1/5`, `don't`), currency/units
    /// (`10%`, `$5`), and standalone non-sentence operators/symbols (`-`, `+`,
    /// `%`, `$`, `/`). Pure sentence punctuation (`.`, `,`, `!`, `?`, `;`, `:`,
    /// quotes, brackets) trims to `""` (`isPunctOnly = true`).
    private static func normalizeWordCore(_ text: String) -> String {
        return trimOuterSentencePunct(text).lowercased()
    }

    /// Standalone high-value negation words that must never be dropped as a
    /// presumed cut-clipped prefix of a following word (`do not` + `notice`).
    private static let standaloneNegationWords: Set<String> = [
        "not", "no", "never", "none", "nor",
    ]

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

    /// True if `left` is a cut-clipped lexical/numeric prefix of `right`
    /// (`dec` of `decision`, `1` of `10%`, `3` of `3.5`, `2/` of `2/6`, `supp` of `supper`).
    private static func isClippedPrefixFragment(_ left: StreamWord, of right: StreamWord) -> Bool {
        let l = trimOuterSentencePunct(left.text).lowercased()
        let r = trimOuterSentencePunct(right.text).lowercased()
        guard !l.isEmpty, r.count > l.count else { return false }
        return r.hasPrefix(l)
    }

    /// Attach `leadingRightPunct` onto the last kept `fromLeft` word in `words`
    /// right before the first `fromRight` word, ONLY if that word lacks
    /// trailing punctuation and the punctuation frame sits right after it
    /// (`w.lexicalStartFrame <= punct.startFrame <= w.lexicalEndFrame + 2`).
    private static func attachLeadingPunctIfValid(
        _ punct: StreamWord?,
        into words: inout [MergedWord],
        vocabulary: [Int: String]
    ) {
        guard let punct else { return }
        let rightIdx = words.firstIndex { !$0.fromLeft && $0.fromRight } ?? words.count
        guard rightIdx > 0 else { return }
        let targetIdx = rightIdx - 1
        let target = words[targetIdx].word
        guard !target.isPunctOnly,
            !hasTrailingSentencePunct(target.text),
            punct.startFrame >= target.lexicalStartFrame,
            punct.startFrame <= target.lexicalEndFrame + 2
        else {
            return
        }
        words[targetIdx].word.appendPunctTokens(punct.tokens, vocabulary: vocabulary)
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
            var lexicalFrames: [Int] = []
            if !vocabulary.isEmpty {
                var s = ""
                for tok in group.tokens {
                    var p = vocabulary[tok.token] ?? ""
                    let stripped = p.hasPrefix("\u{2581}") || p.hasPrefix(" ") ? String(p.dropFirst()) : p
                    if !stripped.isEmpty && !stripped.allSatisfy({ closingPunctChars.contains($0) }) {
                        lexicalFrames.append(tok.frame)
                    }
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
                lexicalFrames = group.tokens.map(\.frame)
            }
            let startFrame = group.tokens.first!.frame
            let endFrame = (group.tokens.map(\.frame).max() ?? startFrame) + 1
            let lexStart = lexicalFrames.min() ?? startFrame
            let lexEnd = (lexicalFrames.max() ?? (endFrame - 1)) + 1
            return StreamWord(
                tokens: group.tokens,
                text: text,
                core: core,
                startsExplicitly: group.explicit,
                isPunctOnly: core.isEmpty,
                isClosingPunctOnly: isPureTrueClosingPunct(text),
                startFrame: startFrame,
                endFrame: endFrame,
                lexicalStartFrame: lexStart,
                lexicalEndFrame: lexEnd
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
        overlapStartFrame: Int? = nil,
        overlapEndFrame: Int? = nil,
        isTruncatedLeftChunk: Bool = false
    ) -> [TokenEmission] {
        if left.isEmpty { return right }
        if right.isEmpty { return left }

        let overlapFrames = max(Int((overlapSeconds / frameDuration).rounded()), 1)

        let leftWords = groupTokensIntoWords(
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
        // - Only true closing sentence punctuation (`. , ! ? ; :`) may attach
        //   to an adjacent bare left word.
        // - Non-closing markerless symbols (`$`, `%`) and lexical continuation
        //   fragments (`ed`, `alked`) are dropped cleanly so we never splice
        //   synthetic tokens (`5$`, `can%`, `walkinged`).
        var leadingRightPunct: StreamWord? = nil
        if let firstRight = rightWords.first, !firstRight.startsExplicitly {
            let removed = rightWords.removeFirst()
            if removed.isClosingPunctOnly {
                leadingRightPunct = removed
            }
        }

        if rightWords.isEmpty {
            var merged = leftWords.map { MergedWord(word: $0, fromLeft: true, fromRight: false) }
            attachLeadingPunctIfValid(leadingRightPunct, into: &merged, vocabulary: vocabulary)
            return merged.flatMap { $0.word.tokens }
        }

        let leftEmittedEnd = leftWords.last!.lexicalEndFrame
        let rightEmittedStart = rightWords.first!.lexicalStartFrame

        // True shared audio window bounds [effOverlapStart, effOverlapEnd).
        // When the caller provides `overlapStartFrame`, `effOverlapEnd` is the
        // true audio cut (`overlapEndFrame ?? overlapStartFrame + overlapFrames`)
        // so unrelated silence or late trailing punctuation never shifts which
        // contested word wins.
        let effOverlapStart: Int
        let effOverlapEnd: Int
        if let overlapStartFrame {
            effOverlapStart = overlapStartFrame
            effOverlapEnd = overlapEndFrame ?? (overlapStartFrame + overlapFrames)
        } else {
            effOverlapStart = min(rightEmittedStart, leftEmittedEnd)
            effOverlapEnd = max(leftEmittedEnd, effOverlapStart + 1)
        }

        // Exact 1-frame boundary tolerance for disjoint streams (`left.last.frame = 179`
        // -> `leftEmittedEnd = 180`; right at `180` enters overlap checking, while
        // right at `181` concatenates cleanly).
        if leftEmittedEnd < rightEmittedStart {
            var merged = leftWords.map { MergedWord(word: $0, fromLeft: true, fromRight: false) }
                + rightWords.map { MergedWord(word: $0, fromLeft: false, fromRight: true) }
            attachLeadingPunctIfValid(leadingRightPunct, into: &merged, vocabulary: vocabulary)
            return merged.flatMap { $0.word.tokens }
        }

        // Bound left overlap to `[effOverlapStart - 1, effOverlapEnd)`, and
        // allow right overlap up to `effOverlapEnd + maxMatchFrameDelta` so
        // real-audio cut-crossing phrases whose RNNT emissions land 1–5 frames
        // past the audio cut (e.g. `n1 +20` `for@186 the@186` vs `for@188 the@189`,
        // `20s +39` `for@186` vs `for@189`) are reconciled as contiguous anchors
        // while `filterUnsupportedShiftedMatches` still blocks isolated shifted
        // repeats like `No,@185` vs `no@189`.
        let minLeftFrame = effOverlapStart - 1
        let maxMatchFrameDelta = 5
        let candidateMatchFrameDelta = 7
        let maxRightFrame = effOverlapEnd + candidateMatchFrameDelta

        let overlapLeft: [IndexedWord] = leftWords.enumerated().compactMap { idx, word in
            guard word.lexicalEndFrame > minLeftFrame else { return nil }
            return IndexedWord(wordIndex: idx, word: word)
        }
        let overlapRight: [IndexedWord] = rightWords.enumerated().compactMap { idx, word in
            guard word.lexicalStartFrame < maxRightFrame else { return nil }
            return IndexedWord(wordIndex: idx, word: word)
        }

        // Prevent internal cross-anchoring inside regrouped equivalent
        // arithmetic/currency expressions (`$5 - $5` vs `$ 5 - $5`,
        // `1 + 1 = 2` vs `1+ 1 = 2`, `- $ 5 - $ 2` vs `-$ 5 - $2`) while
        // preserving identically-segmented runs (`agree/*` `set - 5`).
        let (excludedLeftExprIndices, excludedRightExprIndices) =
            findRegroupedExpressionIndices(
                leftWords: leftWords,
                rightWords: rightWords,
                overlapStartFrame: effOverlapStart,
                overlapEndFrame: effOverlapEnd
            )

        // Base candidate match tolerance: <= 5 frames covers normal cold-start
        // lag, and up to 7 frames is permitted ONLY when
        // `filterUnsupportedShiftedMatches` confirms a contiguous neighbor
        // sharing the same shift within <= 2 frames (`repeat +37.09375`
        // `No,@184->188` + `no.@185->191`).
        func wordsMatch(_ l: IndexedWord, _ r: IndexedWord) -> Bool {
            guard !l.word.isPunctOnly, !r.word.isPunctOnly else { return false }
            guard !excludedLeftExprIndices.contains(l.wordIndex),
                !excludedRightExprIndices.contains(r.wordIndex)
            else {
                return false
            }
            guard l.word.core == r.word.core else { return false }
            let delta = abs(l.word.lexicalStartFrame - r.word.lexicalStartFrame)
            return delta <= candidateMatchFrameDelta
        }

        let contiguous = findContiguousWordMatches(
            left: overlapLeft, right: overlapRight, matcher: wordsMatch)
        let lcs = findWordLCS(left: overlapLeft, right: overlapRight, matcher: wordsMatch)

        let rawMatches = lcs.count > contiguous.count ? lcs : contiguous
        let chosenMatches = filterUnsupportedShiftedMatches(
            rawMatches,
            overlapLeft: overlapLeft,
            overlapRight: overlapRight,
            leftWordCount: leftWords.count,
            rightWords: rightWords,
            overlapEndFrame: effOverlapEnd,
            maxBaseFrameDelta: maxMatchFrameDelta,
            isTruncatedLeftChunk: isTruncatedLeftChunk
        )

        var mergedWords: [MergedWord]
        if !chosenMatches.isEmpty {
            mergedWords = mergeUsingWordMatches(
                matches: chosenMatches,
                overlapLeft: overlapLeft,
                overlapRight: overlapRight,
                leftWords: leftWords,
                rightWords: rightWords,
                overlapStartFrame: effOverlapStart,
                overlapEndFrame: effOverlapEnd,
                vocabulary: vocabulary,
                isTruncatedLeftChunk: isTruncatedLeftChunk
            )
        } else {
            var leftSpan = leftWords
            var rightSpan = rightWords
            trimClippedEdgeFragment(
                leftSpan: &leftSpan,
                rightSpan: &rightSpan,
                overlapEndFrame: effOverlapEnd,
                isTruncatedLeftChunk: isTruncatedLeftChunk
            )
            mergedWords = reconcileWordSpans(
                leftSpan: leftSpan,
                rightSpan: rightSpan,
                overlapStartFrame: effOverlapStart,
                overlapEndFrame: effOverlapEnd
            )
        }

        // Attach leading right closing punctuation in EVERY branch (including
        // overlap/anchored paths), bounded to adjacent bare words.
        attachLeadingPunctIfValid(leadingRightPunct, into: &mergedWords, vocabulary: vocabulary)

        // Drop redundant standalone marked closing punctuation immediately
        // following an already-punctuated word (`can. , go` -> `can. go`).
        mergedWords = dropRedundantMarkedClosingPunct(mergedWords)

        // Collapse ONLY an unmatched cross-window case-only duplicate strictly
        // inside `[effOverlapStart, effOverlapEnd)` within <= 2 frames.
        mergedWords = collapseUnmatchedSeamCaseDuplicate(
            mergedWords,
            overlapStartFrame: effOverlapStart,
            overlapEndFrame: effOverlapEnd
        )

        let flat = mergedWords.flatMap { $0.word.tokens }
        return flat.isEmpty ? left : flat
    }

    /// Require local phrase support (a contiguous matched neighbor within
    /// `<= 8` frames) for any matched word whose emission start shifted by
    /// more than 1 frame. Preserves `shift-with-context` (`go@179 now@184` vs
    /// `go@181 now@184`) and cold-start lags (`architecture@163 decision@174`)
    /// while refusing to collapse isolated distant repeats (`we@164 go@179` vs
    /// `we@164 go@181`).
    private static func filterUnsupportedShiftedMatches(
        _ matches: [(Int, Int)],
        overlapLeft: [IndexedWord],
        overlapRight: [IndexedWord],
        leftWordCount: Int,
        rightWords: [StreamWord],
        overlapEndFrame: Int,
        maxBaseFrameDelta: Int,
        isTruncatedLeftChunk: Bool
    ) -> [(Int, Int)] {
        guard !matches.isEmpty else { return [] }
        let localGapLimit = 8
        var kept: [(Int, Int)] = []
        kept.reserveCapacity(matches.count)

        for idx in 0..<matches.count {
            let (li, ri) = matches[idx]
            let lw = overlapLeft[li].word
            let rw = overlapRight[ri].word
            let shift = rw.lexicalStartFrame - lw.lexicalStartFrame
            let delta = abs(shift)
            if delta <= 1 {
                kept.append((li, ri))
                continue
            }
            let requiresShiftAgreement = delta > maxBaseFrameDelta
            let lostTrailingPunct =
                hasTrailingSentencePunct(lw.text) && !hasTrailingSentencePunct(rw.text)
            var hasFollowingNeighbor = false
            if idx + 1 < matches.count {
                let (nli, nri) = matches[idx + 1]
                let nextL = overlapLeft[nli]
                let nextR = overlapRight[nri]
                if overlapLeft[li].wordIndex + 1 == nextL.wordIndex
                    && overlapRight[ri].wordIndex + 1 == nextR.wordIndex
                {
                    let gapL = max(0, nextL.word.lexicalStartFrame - lw.endFrame)
                    let gapR = max(0, nextR.word.lexicalStartFrame - rw.endFrame)
                    let nextShift =
                        nextR.word.lexicalStartFrame - nextL.word.lexicalStartFrame
                    if min(gapL, gapR) <= localGapLimit
                        && (!requiresShiftAgreement || abs(shift - nextShift) <= 3)
                    {
                        hasFollowingNeighbor = true
                    }
                }
            }
            var hasPrecedingNeighbor = false
            if !hasFollowingNeighbor && idx > 0 {
                let (pli, pri) = matches[idx - 1]
                let prevL = overlapLeft[pli]
                let prevR = overlapRight[pri]
                if prevL.wordIndex + 1 == overlapLeft[li].wordIndex
                    && prevR.wordIndex + 1 == overlapRight[ri].wordIndex
                {
                    let gapL = max(0, lw.lexicalStartFrame - prevL.word.endFrame)
                    let gapR = max(0, rw.lexicalStartFrame - prevR.word.endFrame)
                    if min(gapL, gapR) <= localGapLimit {
                        // A trailing punctuated word whose punctuation vanished
                        // on `right` (`we@181 No,@185` vs `we@181 no@189`,
                        // `you say go.@185` vs `you say go@188 now`) is only
                        // supported by a preceding neighbor when it shares the
                        // same lag (`|shift - prevShift| <= 1`) OR, strictly on
                        // an acoustically truncated non-final 15 s chunk, when
                        // it is a same-case non-negation final word carrying a
                        // cut-edge spurious period immediately continued by a
                        // lowercase word (`turn +39` `Please.`, `form +27`
                        // `approval.`).
                        let prevShift =
                            prevR.word.lexicalStartFrame - prevL.word.lexicalStartFrame
                        let isCutEdgeSpuriousPeriod: Bool = {
                            guard isTruncatedLeftChunk,
                                lostTrailingPunct,
                                overlapLeft[li].wordIndex == leftWordCount - 1,
                                lw.text.hasSuffix("."),
                                lw.endFrame >= overlapEndFrame,
                                !standaloneNegationWords.contains(lw.core),
                                trimOuterSentencePunct(lw.text) == rw.text,
                                shift >= prevShift,
                                shift - prevShift <= 3
                            else {
                                return false
                            }
                            let nextRightIdx = overlapRight[ri].wordIndex + 1
                            guard nextRightIdx < rightWords.count else { return false }
                            let nextRight = rightWords[nextRightIdx]
                            return nextRight.text.first?.isLowercase == true
                                && nextRight.lexicalStartFrame <= rw.lexicalEndFrame + 5
                        }()
                        if (!requiresShiftAgreement
                            && (!lostTrailingPunct
                                || abs(shift - prevShift) <= 1
                                || isCutEdgeSpuriousPeriod))
                            || (requiresShiftAgreement
                                && ((!lostTrailingPunct && abs(shift - prevShift) <= 3)
                                    || abs(shift - prevShift) <= 1
                                    || (isCutEdgeSpuriousPeriod && shift - prevShift <= 2)))
                        {
                            hasPrecedingNeighbor = true
                        }
                    }
                }
            }
            if hasFollowingNeighbor || hasPrecedingNeighbor {
                kept.append((li, ri))
            }
        }
        return kept
    }

    /// Drop at most ONE clipped or cut-crossing trailing word on `leftSpan`
    /// right at `left`'s truncation cut:
    /// - numeric / dotted-numeric prefix containment (`1` < `10%`, `3` / `3.`
    ///   < `3.5` / `3.5mm`, `5` < `5%`, `2/` < `2/6`) near the cut,
    /// - alphabetic clipped prefix (`C` < `CSV`, `mach` < `machine`, `sp` <
    ///   `spacer`, `dec` < `decision`, `supp` < `supper`, `Ple` < `Please`) at
    ///   the cut edge (and on truncated non-final 15 s chunks, also cut-frame
    ///   prefixes like `to@186` < `today@188`, `can@186` < `cannot@188..189`),
    ///   NEVER deleting standalone negations (`not` + `notify`/`notice` in
    ///   `direct +34.375` and `test/A1..A5`) or un-truncated two-word phrases
    ///   (`can` + `cancel`, `to` + `town`), OR
    /// - exact same bare lexical word crossing `overlapEndFrame` (`for@186` ==
    ///   `for@189`), requiring neither side to carry trailing sentence
    ///   punctuation so intentional repeats like `No,@185` + `no@189` survive.
    private static func trimClippedEdgeFragment(
        leftSpan: inout [StreamWord],
        rightSpan: inout [StreamWord],
        overlapEndFrame: Int,
        isTruncatedLeftChunk: Bool = false,
        lastLeftAnchorCore: String? = nil,
        prevLeftAnchorCore: String? = nil,
        lastLeftAnchorStartFrame: Int? = nil,
        lastLeftAnchorEndFrame: Int? = nil,
        lastRightAnchorEndFrame: Int? = nil,
        lastAnchorShift: Int = 0
    ) {
        // Never trim an equivalent expression span that will reconcile atomically.
        if !leftSpan.isEmpty, !rightSpan.isEmpty,
            let keyL = canonicalExpressionKey(leftSpan[...]),
            keyL == canonicalExpressionKey(rightSpan[...])
        {
            return
        }

        // On a truncated non-final 15 s chunk, drop an RNNT final-frame stall
        // loop repeating the immediately preceding anchored word on frame
        // `overlapEndFrame - 1` (`no, no, no, no,` in `repeat/2327` and
        // `twono/2336`, or a single extra `no.@186` when the anchor itself is
        // on frame 186 or already followed an identical anchored copy in
        // `repeat/2051,2319,2376,2380` and `twono/2095,2108,2347,2379..2395`).
        if isTruncatedLeftChunk,
            let anchorCore = lastLeftAnchorCore,
            !leftSpan.isEmpty,
            leftSpan.allSatisfy({
                $0.lexicalStartFrame >= overlapEndFrame - 1 && $0.core == anchorCore
            })
        {
            let anchorOnFinalFrame = lastLeftAnchorStartFrame.map({ $0 >= overlapEndFrame - 1 }) == true
            let repeatedAnchorAtCut =
                prevLeftAnchorCore == anchorCore
                && lastLeftAnchorEndFrame.map({ $0 >= overlapEndFrame - 1 }) == true
            if leftSpan.count >= 2
                || (rightSpan.first?.core != anchorCore && (anchorOnFinalFrame || repeatedAnchorAtCut))
            {
                leftSpan.removeAll()
                return
            }
        }

        // On a truncated non-final 15 s chunk, drop a final-frame two-word
        // hallucinated prefix+echo guess (`we can go.@186` vs `we cannot@191 go@194`
        // in `twice +17.625`) without ever touching standalone negations.
        if isTruncatedLeftChunk, leftSpan.count >= 2, rightSpan.count >= 2 {
            let lw0 = leftSpan[leftSpan.count - 2]
            let lw1 = leftSpan[leftSpan.count - 1]
            let rw0 = rightSpan[0]
            let rw1 = rightSpan[1]
            if lw0.lexicalEndFrame >= overlapEndFrame
                && lw1.lexicalEndFrame >= overlapEndFrame
                && !standaloneNegationWords.contains(lw0.core)
                && !standaloneNegationWords.contains(lw1.core)
                && !hasTrailingSentencePunct(lw0.text)
                && isClippedPrefixFragment(lw0, of: rw0)
                && lw1.core == rw1.core
                && rw0.lexicalStartFrame >= lw0.lexicalStartFrame
                && rw0.lexicalStartFrame <= lw0.lexicalEndFrame + 5
            {
                leftSpan.removeLast(2)
                return
            }
        }

        guard let lw = leftSpan.last, let rw = rightSpan.first else { return }
        guard rw.lexicalStartFrame >= lw.lexicalStartFrame else { return }

        let isDottedLiteralPrefix: Bool = {
            guard lw.text.hasSuffix(".") else { return false }
            let lLower = lw.text.lowercased()
            let rLower = rw.text.lowercased()
            guard rLower.hasPrefix(lLower), rLower.count > lLower.count else { return false }
            let nextIdx = rLower.index(rLower.startIndex, offsetBy: lLower.count)
            return rLower[nextIdx].unicodeScalars.allSatisfy {
                CharacterSet.alphanumerics.contains($0)
            }
        }()

        let nearLeftCut =
            lw.endFrame >= overlapEndFrame - (isDottedLiteralPrefix ? 4 : 2)
        guard nearLeftCut else { return }

        let isNumericPrefix =
            lw.core.first?.isNumber == true
            || (lw.core.count >= 2
                && (lw.core.first == "$" || lw.core.first == "-" || lw.core.first == "+")
                && lw.core.dropFirst().first?.isNumber == true)
        let numericClippedPrefix = isNumericPrefix
            && (!hasTrailingSentencePunct(lw.text) || isDottedLiteralPrefix)
            && rw.lexicalStartFrame <= lw.lexicalEndFrame + 3
            && (isDottedLiteralPrefix || isClippedPrefixFragment(lw, of: rw))

        let squishedAtCut =
            lastAnchorShift >= 3
            && lw.lexicalStartFrame >= overlapEndFrame - 1
            && lastLeftAnchorStartFrame.map({ lw.lexicalStartFrame <= $0 + 1 }) == true
            && lastRightAnchorEndFrame.map({ rw.lexicalStartFrame <= $0 + 1 }) == true
        let truncatedAlphaGapAllowance = squishedAtCut ? min(5, lastAnchorShift) : 2
        let alphaAtCut =
            (lw.lexicalEndFrame >= overlapEndFrame - 1
                && rw.lexicalStartFrame <= overlapEndFrame
                && rw.lexicalStartFrame <= lw.lexicalEndFrame)
            || (isTruncatedLeftChunk
                && lw.lexicalEndFrame >= overlapEndFrame - 1
                && rw.lexicalStartFrame <= lw.lexicalEndFrame + truncatedAlphaGapAllowance)

        // Standalone negations (`not`, `no`, ...) are never dropped as prefixes
        // UNLESS, on a truncated chunk, the immediately preceding word (anchor
        // or already-emitted prior word in `leftSpan`) is that exact negation
        // (`do not@184->185` + cut-edge clipped `not@186` of `notify@187`, or
        // `do not@184 not@186` vs `do notify@187`). Never drop the sole `not`
        // in `do not@185` vs `do notify@185..189` (`notify/2060`).
        let prevLeftCore =
            leftSpan.count >= 2 ? leftSpan[leftSpan.count - 2].core : lastLeftAnchorCore
        let safeForNegation =
            !standaloneNegationWords.contains(lw.core)
            || (isTruncatedLeftChunk
                && prevLeftCore == lw.core
                && lw.lexicalEndFrame >= overlapEndFrame
                && rw.lexicalStartFrame <= lw.lexicalEndFrame)

        let alphabeticClippedPrefix = !isNumericPrefix
            && !hasTrailingSentencePunct(lw.text)
            && safeForNegation
            && alphaAtCut
            && isClippedPrefixFragment(lw, of: rw)

        let sameBareWordAcrossCut = !lw.isPunctOnly
            && !rw.isPunctOnly
            && !hasTrailingSentencePunct(lw.text)
            && !hasTrailingSentencePunct(rw.text)
            && lw.core == rw.core
            && rw.lexicalStartFrame >= overlapEndFrame
            && rw.lexicalStartFrame <= lw.lexicalEndFrame + 3

        if numericClippedPrefix || alphabeticClippedPrefix || sameBareWordAcrossCut {
            leftSpan.removeLast()
        }
    }

    /// True if a cold-start `right` prefix word is a lexically related cut-in
    /// re-reading of an existing `left` overlap word (exact core, suffix/prefix
    /// fragment like `CSV`->`V`/`SV`, `into`->`to`, `return`->`turn`,
    /// `item`->`items`, `%`->`percent`, `mm`->`millimeters`, or overlapping
    /// subword hallucination like `repeat,`->`Pete,`).
    private static func isLexicalCutInArtifact(left lw: StreamWord, right rw: StreamWord) -> Bool {
        guard !lw.isPunctOnly, !rw.isPunctOnly else { return false }
        if lw.core == rw.core { return true }
        if lw.core.hasSuffix(rw.core) || lw.core.hasPrefix(rw.core) || rw.core.hasPrefix(lw.core) {
            return true
        }
        if lw.text.contains("%") && rw.core == "percent" { return true }
        if lw.core == "mm" && rw.core.hasPrefix("millimeter") { return true }
        if lw.core.count >= 4 && rw.core.count >= 3
            && lw.core.contains(String(rw.core.prefix(2)))
            && rw.lexicalStartFrame <= lw.endFrame + 1
        {
            return true
        }
        return false
    }

    /// Drop cold-start cut-in hallucinations at the start of `rightPrefix`
    /// (`lexicalStartFrame <= overlapStartFrame + 8`) ONLY when `leftPrefix`
    /// actually decoded speech inside the overlap right ahead of it AND `rw`
    /// either is lexically related to that left overlap word (`CSV`->`V`,
    /// `return`->`turn`, `repeat,`->`Pete,`) OR directly overlaps the exact
    /// frame span of `firstLeftAnchor` (`So@169` on `do@169`), never deleting
    /// an unrelated spoken word like `not@169` in an open gap before `go@177`.
    private static func trimRightCutInArtifacts(
        leftPrefix: [StreamWord],
        firstLeftAnchor: StreamWord,
        rightPrefix: inout [StreamWord],
        overlapStartFrame: Int
    ) {
        guard !leftPrefix.isEmpty, !rightPrefix.isEmpty else { return }
        let cutInHorizon = overlapStartFrame + 8
        while let rw = rightPrefix.first, rw.lexicalStartFrame <= cutInHorizon {
            let collidesWithAnchor =
                rw.lexicalStartFrame >= firstLeftAnchor.lexicalStartFrame
                && rw.lexicalStartFrame < firstLeftAnchor.lexicalEndFrame
            let backedByLeftOverlap = leftPrefix.contains { lw in
                lw.lexicalEndFrame > overlapStartFrame
                    && rw.lexicalStartFrame <= lw.lexicalEndFrame + 5
                    && (isLexicalCutInArtifact(left: lw, right: rw) || collidesWithAnchor)
            }
            if backedByLeftOverlap {
                rightPrefix.removeFirst()
            } else {
                break
            }
        }
    }

    private static func dropRedundantMarkedClosingPunct(_ words: [MergedWord]) -> [MergedWord] {
        guard words.count > 1 else { return words }
        var out: [MergedWord] = []
        out.reserveCapacity(words.count)
        for curr in words {
            if curr.word.isClosingPunctOnly,
                let prev = out.last,
                !prev.word.isPunctOnly,
                hasTrailingSentencePunct(prev.word.text)
            {
                continue
            }
            out.append(curr)
        }
        return out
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
                    frameDist += abs(left[k].word.lexicalStartFrame - right[l].word.lexicalStartFrame)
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

        var dpLen = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        var dpDist = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)

        for i in 1...m {
            for j in 1...n {
                var bestLen = dpLen[i - 1][j]
                var bestDist = dpDist[i - 1][j]
                if dpLen[i][j - 1] > bestLen
                    || (dpLen[i][j - 1] == bestLen && dpDist[i][j - 1] < bestDist)
                {
                    bestLen = dpLen[i][j - 1]
                    bestDist = dpDist[i][j - 1]
                }
                if matcher(left[i - 1], right[j - 1]) {
                    let candLen = dpLen[i - 1][j - 1] + 1
                    let candDist =
                        dpDist[i - 1][j - 1]
                        + abs(left[i - 1].word.lexicalStartFrame - right[j - 1].word.lexicalStartFrame)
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
                    + abs(left[i - 1].word.lexicalStartFrame - right[j - 1].word.lexicalStartFrame)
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
    /// word-by-word using half-open **lexical** frame intervals
    /// `[lexicalStartFrame, lexicalEndFrame)` against the true shared audio
    /// edges `[overlapStartFrame, overlapEndFrame)`:
    /// - Disjoint lexical words (`a.lexicalEndFrame <= b.lexicalStartFrame`)
    ///   are ALL preserved in chronological order (late trailing punctuation
    ///   cannot cause a false collision).
    /// - Contested overlapping lexical intervals are resolved as whole
    ///   alternatives, picking the side farther from its true audio cut edge.
    private static let expressionOperatorChars: Set<Character> = [
        "-", "+", "*", "/", "%", "$", "=", "_",
    ]

    private static func isPureExpressionOperator(_ word: StreamWord) -> Bool {
        !word.core.isEmpty && word.core.allSatisfy { expressionOperatorChars.contains($0) }
    }

    private static let spokenExpressionOperators: Set<String> = [
        "minus", "plus", "percent",
    ]

    private static func isExpressionSpanWord(_ word: StreamWord) -> Bool {
        guard !word.core.isEmpty else { return false }
        if spokenExpressionOperators.contains(word.core) { return true }
        // `word.core` has already stripped outer sentence-edge punctuation, so
        // any `,` remaining here is an internal thousands separator (`1,000`).
        return word.core.allSatisfy {
            $0.isNumber || $0 == "." || $0 == "," || expressionOperatorChars.contains($0)
        }
    }

    private static func extractMaximalExpressionRuns(
        in words: [StreamWord]
    ) -> [(range: Range<Int>, key: String, cores: [String], startFrame: Int, endFrame: Int)] {
        var runs: [(Range<Int>, String, [String], Int, Int)] = []
        var i = 0
        while i < words.count {
            guard isExpressionSpanWord(words[i]) else {
                i += 1
                continue
            }
            var j = i + 1
            while j < words.count && isExpressionSpanWord(words[j]) {
                j += 1
            }
            // Trim bare leading/trailing spoken words when not needed, and keep
            // only runs that contain both a digit and an operator.
            let slice = words[i..<j]
            if slice.contains(where: { $0.core.contains(where: \.isNumber) }),
                let key = canonicalExpressionKey(slice)
            {
                runs.append((
                    i..<j,
                    key,
                    slice.map(\.core),
                    slice.first!.lexicalStartFrame,
                    slice.last!.lexicalEndFrame
                ))
            }
            i = j
        }
        return runs
    }

    /// Identify maximal equivalent arithmetic/currency expression spans whose
    /// word segmentation differs across `leftWords` and `rightWords` (e.g.
    /// `$5 - $5` vs `$ 5 - $5`, `1 + 1 = 2` vs `1+ 1 = 2`, `- $ 5 - $ 2` vs
    /// `-$ 5 - $2`) so single-word LCS never cross-anchors repeated operands or
    /// operators inside the expression while identically-segmented spans
    /// (`agree/*`) keep normal anchoring.
    private static func findRegroupedExpressionIndices(
        leftWords: [StreamWord],
        rightWords: [StreamWord],
        overlapStartFrame: Int,
        overlapEndFrame: Int
    ) -> (Set<Int>, Set<Int>) {
        let leftRuns = extractMaximalExpressionRuns(in: leftWords)
        let rightRuns = extractMaximalExpressionRuns(in: rightWords)
        guard !leftRuns.isEmpty, !rightRuns.isEmpty else { return ([], []) }
        var excludedL: Set<Int> = []
        var excludedR: Set<Int> = []
        let minFrame = overlapStartFrame - 2
        let maxFrame = overlapEndFrame + 7
        for lr in leftRuns {
            guard lr.endFrame > minFrame else { continue }
            for rr in rightRuns {
                guard rr.startFrame < maxFrame else { continue }
                guard lr.key == rr.key, lr.cores != rr.cores else { continue }
                if abs(lr.startFrame - rr.startFrame) <= 5
                    && abs(lr.endFrame - rr.endFrame) <= 5
                {
                    for idx in lr.range { excludedL.insert(idx) }
                    for idx in rr.range { excludedR.insert(idx) }
                }
            }
        }
        return (excludedL, excludedR)
    }

    /// Canonical key for a 1..6-word numeric/operator expression span (or pure
    /// multi-operator split like `%-` vs `%` + `-`, `-$` vs `-` + `$`) so split
    /// vs grouped encodings reconcile atomically without dropping operators or
    /// duplicating operands.
    private static func canonicalExpressionKey(
        _ words: ArraySlice<StreamWord>,
        allowClippedTrailingOperator: Bool = false
    ) -> String? {
        guard !words.isEmpty else { return nil }
        var hasDigit = false
        for w in words where w.core.contains(where: \.isNumber) {
            hasDigit = true
            break
        }
        let allPureOperators = words.allSatisfy { w in
            !w.core.isEmpty && w.core.allSatisfy { expressionOperatorChars.contains($0) }
        }
        guard hasDigit || allPureOperators else { return nil }
        var out = ""
        for (offset, w) in words.enumerated() {
            let isLast = offset == words.count - 1
            switch w.core {
            case "minus": out += "-"
            case "plus": out += "+"
            case "percent": out += "%"
            case "min" where allowClippedTrailingOperator && isLast: out += "-"
            case "pl" where allowClippedTrailingOperator && isLast: out += "+"
            case "per" where allowClippedTrailingOperator && isLast: out += "%"
            default: out += w.core
            }
        }
        guard out.contains(where: { expressionOperatorChars.contains($0) }) else {
            return nil
        }
        return out
    }

    private static func matchEquivalentExpressionRun(
        leftLex: [StreamWord],
        li: Int,
        rightLex: [StreamWord],
        ri: Int,
        overlapEndFrame: Int
    ) -> (Int, Int, Bool)? {
        let maxA = min(12, leftLex.count - li)
        let maxB = min(12, rightLex.count - ri)
        guard maxA >= 1, maxB >= 1 else { return nil }
        for a in stride(from: maxA, through: 1, by: -1) {
            let leftRun = leftLex[li..<(li + a)]
            let atLeftCut =
                li + a == leftLex.count && leftRun.last!.endFrame >= overlapEndFrame - 1
            let exactKeyL = canonicalExpressionKey(leftRun)
            let clippedKeyL =
                atLeftCut
                ? canonicalExpressionKey(leftRun, allowClippedTrailingOperator: true)
                : nil
            guard exactKeyL != nil || clippedKeyL != nil else { continue }
            for b in stride(from: maxB, through: 1, by: -1) {
                let rightRun = rightLex[ri..<(ri + b)]
                guard let keyR = canonicalExpressionKey(rightRun) else { continue }
                let startDiff = abs(
                    leftRun.first!.lexicalStartFrame - rightRun.first!.lexicalStartFrame)
                if let keyL = exactKeyL, keyL == keyR {
                    let endDiff = abs(
                        leftRun.last!.lexicalEndFrame - rightRun.last!.lexicalEndFrame)
                    if a + b > 2 || isPureExpressionOperator(leftRun.first!) {
                        if startDiff <= 5 && endDiff <= 5 {
                            return (a, b, false)
                        }
                    } else if startDiff <= 2 && endDiff <= 2 {
                        // Single-token operator-bearing expressions (`$5`, `-5`,
                        // `5%`) dropped by `filterUnsupportedShiftedMatches`
                        // when isolated >8 frames from neighbors must still
                        // reconcile rather than double (`set $5 $5 now`).
                        return (a, b, false)
                    }
                }
                if let keyL = clippedKeyL,
                    keyR.count > keyL.count,
                    keyR.hasPrefix(keyL),
                    startDiff <= 3
                {
                    return (a, b, true)
                }
            }
        }
        return nil
    }

    private static func hasAlphanumericChar(_ word: StreamWord) -> Bool {
        word.core.unicodeScalars.contains { CharacterSet.alphanumerics.contains($0) }
    }

    private static func lexicalIntervalsOverlap(_ a: StreamWord, _ b: StreamWord) -> Bool {
        a.lexicalStartFrame < b.lexicalEndFrame && b.lexicalStartFrame < a.lexicalEndFrame
    }

    private static func reconcileWordSpans(
        leftSpan: [StreamWord],
        rightSpan: [StreamWord],
        overlapStartFrame: Int,
        overlapEndFrame: Int,
        precedingAnchorCore: String? = nil
    ) -> [MergedWord] {
        // Exclude standalone punctuation-only groups (`isPunctOnly`) from
        // lexical collision clustering so a spanning `▁@181 .@182` group can
        // never bridge across into a neighboring spoken word (`go@182`) and
        // defeat a spoken negation (`not@181`). Also drop standalone
        // non-alphanumeric symbols (`-`, `+`, `*`, `/`, `%`, `=`, `$`, `_`)
        // that overlap an opposite-side alphanumeric word that does NOT contain
        // that symbol (`do not cancel` vs `do - cancel`), while preserving
        // equivalent split/grouped signed expressions (`set - 5` vs `set -5`,
        // `5 %` vs `5%`, `8 - 2` vs `8-2`) and disjoint symbols.
        let rawLeftLex = leftSpan.filter { !$0.isPunctOnly }
        let rawRightLex = rightSpan.filter { !$0.isPunctOnly }
        let leftLex = rawLeftLex.filter { lw in
            hasAlphanumericChar(lw)
                || !rawRightLex.contains { rw in
                    rw.core.contains(where: \.isLetter)
                        && lexicalIntervalsOverlap(lw, rw)
                        && !lw.core.contains(where: { rw.text.contains($0) })
                }
        }
        let rightLex = rawRightLex.filter { rw in
            hasAlphanumericChar(rw)
                || !rawLeftLex.contains { lw in
                    lw.core.contains(where: \.isLetter)
                        && lexicalIntervalsOverlap(lw, rw)
                        && !rw.core.contains(where: { lw.text.contains($0) })
                }
        }

        if leftLex.isEmpty && rightLex.isEmpty {
            return leftSpan.isEmpty
                ? rightSpan.map { MergedWord(word: $0, fromLeft: false, fromRight: true) }
                : leftSpan.map { MergedWord(word: $0, fromLeft: true, fromRight: false) }
        }
        if leftLex.isEmpty {
            return rightLex.map { MergedWord(word: $0, fromLeft: false, fromRight: true) }
        }
        if rightLex.isEmpty {
            return leftLex.map { MergedWord(word: $0, fromLeft: true, fromRight: false) }
        }

        var result: [MergedWord] = []
        var li = 0
        var ri = 0

        while li < leftLex.count && ri < rightLex.count {
            if let (a, b, forceRight) = matchEquivalentExpressionRun(
                leftLex: leftLex, li: li, rightLex: rightLex, ri: ri,
                overlapEndFrame: overlapEndFrame)
            {
                let clusterL = Array(leftLex[li..<(li + a)])
                let clusterR = Array(rightLex[ri..<(ri + b)])
                li += a
                ri += b
                let chooseRight: Bool
                if forceRight {
                    chooseRight = true
                } else {
                    let leftMargin2 =
                        2 * overlapEndFrame
                        - (clusterL.first!.lexicalStartFrame + clusterL.last!.lexicalEndFrame)
                    let rightMargin2 =
                        (clusterR.first!.lexicalStartFrame + clusterR.last!.lexicalEndFrame)
                        - 2 * overlapStartFrame
                    chooseRight = rightMargin2 > leftMargin2
                }
                if chooseRight {
                    // Never allow `right` swallowing a standalone negation into
                    // the following word (`not notify`/`not notif`/`not not` vs
                    // `notify` in `notify +28.125/+31.1875` and `notice/216`, or
                    // sole `not@185` vs `notify@185..189` in `notify/2060`) to
                    // erase the negation decoded by `left`.
                    if let lw0 = clusterL.first,
                        standaloneNegationWords.contains(lw0.core),
                        !clusterR.contains(where: { standaloneNegationWords.contains($0.core) }),
                        let rw0 = clusterR.first
                    {
                        let prevEmittedCore = result.last?.word.core ?? precedingAnchorCore
                        let swallowedMultiWord =
                            clusterL.count >= 2
                            && (clusterL[1].core == rw0.core
                                || isClippedPrefixFragment(clusterL[1], of: rw0))
                        let swallowedSoleNegation =
                            clusterL.count == 1
                            && prevEmittedCore != lw0.core
                            && isClippedPrefixFragment(lw0, of: rw0)
                        if swallowedMultiWord || swallowedSoleNegation {
                            result.append(MergedWord(word: lw0, fromLeft: true, fromRight: false))
                        }
                    }
                    for w in clusterR {
                        result.append(MergedWord(word: w, fromLeft: false, fromRight: true))
                    }
                } else {
                    for w in clusterL {
                        result.append(MergedWord(word: w, fromLeft: true, fromRight: false))
                    }
                }
                continue
            }
            let lw = leftLex[li]
            let rw = rightLex[ri]
            if lw.lexicalEndFrame <= rw.lexicalStartFrame {
                result.append(MergedWord(word: lw, fromLeft: true, fromRight: false))
                li += 1
            } else if rw.lexicalEndFrame <= lw.lexicalStartFrame {
                result.append(MergedWord(word: rw, fromLeft: false, fromRight: true))
                ri += 1
            } else {
                var clusterL: [StreamWord] = [lw]
                var clusterR: [StreamWord] = [rw]
                var clusterEnd = max(lw.lexicalEndFrame, rw.lexicalEndFrame)
                li += 1
                ri += 1
                while true {
                    var grew = false
                    while li < leftLex.count && leftLex[li].lexicalStartFrame < clusterEnd {
                        clusterEnd = max(clusterEnd, leftLex[li].lexicalEndFrame)
                        clusterL.append(leftLex[li])
                        li += 1
                        grew = true
                    }
                    while ri < rightLex.count && rightLex[ri].lexicalStartFrame < clusterEnd {
                        clusterEnd = max(clusterEnd, rightLex[ri].lexicalEndFrame)
                        clusterR.append(rightLex[ri])
                        ri += 1
                        grew = true
                    }
                    if !grew { break }
                }

                // Prefer a cluster containing alphanumeric words over a pure
                // symbol-only cluster; otherwise compare margins against the
                // TRUE shared audio cut edges `[overlapStartFrame, overlapEndFrame)`.
                let leftHasAlpha = clusterL.contains(where: hasAlphanumericChar)
                let rightHasAlpha = clusterR.contains(where: hasAlphanumericChar)
                let chooseRight: Bool
                if leftHasAlpha != rightHasAlpha {
                    chooseRight = rightHasAlpha
                } else {
                    let leftMargin2 =
                        2 * overlapEndFrame
                        - (clusterL.first!.lexicalStartFrame + clusterL.last!.lexicalEndFrame)
                    let rightMargin2 =
                        (clusterR.first!.lexicalStartFrame + clusterR.last!.lexicalEndFrame)
                        - 2 * overlapStartFrame
                    chooseRight = rightMargin2 > leftMargin2
                }
                if chooseRight {
                    // Never allow `right` swallowing a standalone negation into
                    // the following word (`not notify`/`not notif`/`not not` vs
                    // `notify` in `notify +28.125/+31.1875` and `notice/216`, or
                    // sole `not@185` vs `notify@185..189` in `notify/2060`) to
                    // erase the negation decoded by `left`.
                    if let lw0 = clusterL.first,
                        standaloneNegationWords.contains(lw0.core),
                        !clusterR.contains(where: { standaloneNegationWords.contains($0.core) }),
                        let rw0 = clusterR.first
                    {
                        let prevEmittedCore = result.last?.word.core ?? precedingAnchorCore
                        let swallowedMultiWord =
                            clusterL.count >= 2
                            && (clusterL[1].core == rw0.core
                                || isClippedPrefixFragment(clusterL[1], of: rw0))
                        let swallowedSoleNegation =
                            clusterL.count == 1
                            && prevEmittedCore != lw0.core
                            && isClippedPrefixFragment(lw0, of: rw0)
                        if swallowedMultiWord || swallowedSoleNegation {
                            result.append(MergedWord(word: lw0, fromLeft: true, fromRight: false))
                        }
                    }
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
        while li < leftLex.count {
            result.append(MergedWord(word: leftLex[li], fromLeft: true, fromRight: false))
            li += 1
        }
        while ri < rightLex.count {
            result.append(MergedWord(word: rightLex[ri], fromLeft: false, fromRight: true))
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
        overlapStartFrame: Int,
        overlapEndFrame: Int,
        vocabulary: [Int: String],
        isTruncatedLeftChunk: Bool = false
    ) -> [MergedWord] {
        let leftIndices = matches.map { overlapLeft[$0.0].wordIndex }
        let rightIndices = matches.map { overlapRight[$0.1].wordIndex }
        var result: [MergedWord] = []

        // 1. Prefix before first anchor: drop right's cold-start cut-in
        // hallucinations when left has full uninterrupted context, then
        // reconcile remaining spans.
        if let firstLeft = leftIndices.first, let firstRight = rightIndices.first {
            let leftPrefix = Array(leftWords[..<firstLeft])
            var rightPrefix = Array(rightWords[..<firstRight])
            trimRightCutInArtifacts(
                leftPrefix: leftPrefix,
                firstLeftAnchor: leftWords[firstLeft],
                rightPrefix: &rightPrefix,
                overlapStartFrame: overlapStartFrame
            )
            result.append(
                contentsOf: reconcileWordSpans(
                    leftSpan: leftPrefix,
                    rightSpan: rightPrefix,
                    overlapStartFrame: overlapStartFrame,
                    overlapEndFrame: overlapEndFrame
                )
            )
        }

        // 2. Anchored words + per-word lexical interval reconciliation for gaps.
        for idx in 0..<matches.count {
            let li = leftIndices[idx]
            let ri = rightIndices[idx]
            var anchorWord = leftWords[li]
            let rightWord = rightWords[ri]
            let isLastLeftWord = (li == leftWords.count - 1)
            let nextLi = idx + 1 < matches.count ? leftIndices[idx + 1] : leftWords.count
            let nextRi = idx + 1 < matches.count ? rightIndices[idx + 1] : rightWords.count
            let gapLeft = nextLi > li + 1 ? Array(leftWords[(li + 1)..<nextLi]) : []
            let gapRight = nextRi > ri + 1 ? Array(rightWords[(ri + 1)..<nextRi]) : []

            // Adopt right's trailing punctuation when left is bare and either
            // at the end of left or immediately adjacent to the next anchor
            // (`gapLeft.isEmpty`, so e.g. `swift-21` `can not` never copies `,`).
            if !hasTrailingSentencePunct(anchorWord.text)
                && hasTrailingSentencePunct(rightWord.text)
                && (isLastLeftWord || (gapLeft.isEmpty && gapRight.isEmpty))
            {
                let punctToks = trailingPunctTokens(of: rightWord, vocabulary: vocabulary)
                if !punctToks.isEmpty {
                    anchorWord.appendPunctTokens(punctToks, vocabulary: vocabulary)
                }
            } else if isLastLeftWord
                && anchorWord.text.hasSuffix(".")
                && !rightWord.text.hasSuffix(".")
                && anchorWord.endFrame >= overlapEndFrame - 2
            {
                if hasTrailingSentencePunct(rightWord.text) {
                    // Left emitted a spurious period right at the cut edge (`>= overlapEnd - 2`)
                    // while right replaced it with non-terminal punctuation (e.g. `,`).
                    let leftPunctCount = trailingPunctTokens(of: anchorWord, vocabulary: vocabulary).count
                    let rightPunctToks = trailingPunctTokens(of: rightWord, vocabulary: vocabulary)
                    anchorWord.replaceTrailingPunctTokens(
                        dropCount: leftPunctCount,
                        with: rightPunctToks,
                        vocabulary: vocabulary
                    )
                } else if ri + 1 < rightWords.count {
                    // Left emitted a spurious sentence-ending period right at
                    // the truncation cut (`Please.@186`) while right continues
                    // immediately with a bare lowercase word (`Please@188 do@191`).
                    let nextRight = rightWords[ri + 1]
                    if nextRight.text.first?.isLowercase == true
                        && nextRight.lexicalStartFrame <= rightWord.lexicalEndFrame + 5
                    {
                        let leftPunctCount = trailingPunctTokens(of: anchorWord, vocabulary: vocabulary).count
                        anchorWord.replaceTrailingPunctTokens(
                            dropCount: leftPunctCount,
                            with: [],
                            vocabulary: vocabulary
                        )
                    }
                }
            }
            result.append(MergedWord(word: anchorWord, fromLeft: true, fromRight: true))

            guard idx < matches.count - 1 else { continue }
            result.append(
                contentsOf: reconcileWordSpans(
                    leftSpan: gapLeft,
                    rightSpan: gapRight,
                    overlapStartFrame: overlapStartFrame,
                    overlapEndFrame: overlapEndFrame
                )
            )
        }

        // 3. Suffix after last anchor: drop clipped cut-edge fragments at the
        // end of `leftSuffix` when `rightSuffix` emits the complete word right
        // across the cut, then reconcile remaining spans.
        if let lastLeft = leftIndices.last, let lastRight = rightIndices.last {
            var leftSuffix = lastLeft + 1 < leftWords.count ? Array(leftWords[(lastLeft + 1)...]) : []
            var rightSuffix =
                lastRight + 1 < rightWords.count ? Array(rightWords[(lastRight + 1)...]) : []
            let prevLeftAnchorCore =
                leftIndices.count >= 2 ? leftWords[leftIndices[leftIndices.count - 2]].core : nil
            trimClippedEdgeFragment(
                leftSpan: &leftSuffix,
                rightSpan: &rightSuffix,
                overlapEndFrame: overlapEndFrame,
                isTruncatedLeftChunk: isTruncatedLeftChunk,
                lastLeftAnchorCore: leftWords[lastLeft].core,
                prevLeftAnchorCore: prevLeftAnchorCore,
                lastLeftAnchorStartFrame: leftWords[lastLeft].lexicalStartFrame,
                lastLeftAnchorEndFrame: leftWords[lastLeft].endFrame,
                lastRightAnchorEndFrame: rightWords[lastRight].lexicalEndFrame,
                lastAnchorShift: rightWords[lastRight].lexicalStartFrame
                    - leftWords[lastLeft].lexicalStartFrame
            )
            result.append(
                contentsOf: reconcileWordSpans(
                    leftSpan: leftSuffix,
                    rightSpan: rightSuffix,
                    overlapStartFrame: overlapStartFrame,
                    overlapEndFrame: overlapEndFrame,
                    precedingAnchorCore: leftWords[lastLeft].core
                )
            )
        }

        return result
    }

    /// Collapse an adjacent case-only variant duplicate ONLY when `prev` came
    /// exclusively from `left` (`!prev.fromRight`), `curr` came exclusively
    /// from `right` (`!curr.fromLeft`), BOTH sit strictly inside the shared
    /// audio window `[overlapStartFrame, overlapEndFrame)`, their lexical
    /// starts are within `<= 1` frame, neither carries trailing punctuation
    /// (preserving `"No,"` vs `"no"`), and their texts differ ONLY in casing.
    private static func collapseUnmatchedSeamCaseDuplicate(
        _ words: [MergedWord],
        overlapStartFrame: Int,
        overlapEndFrame: Int
    ) -> [MergedWord] {
        guard words.count > 1 else { return words }
        var out: [MergedWord] = []
        out.reserveCapacity(words.count)
        for curr in words {
            if let prev = out.last,
                prev.fromLeft && !prev.fromRight,
                !curr.fromLeft && curr.fromRight,
                !prev.word.isPunctOnly && !curr.word.isPunctOnly,
                prev.word.lexicalStartFrame >= overlapStartFrame,
                curr.word.lexicalStartFrame < overlapEndFrame,
                prev.word.core == curr.word.core,
                curr.word.core.first?.isLetter == true,
                !hasTrailingSentencePunct(prev.word.text),
                !hasTrailingSentencePunct(curr.word.text),
                abs(curr.word.lexicalStartFrame - prev.word.lexicalStartFrame) <= 1
            {
                if prev.word.text != curr.word.text
                    && prev.word.text.lowercased() == curr.word.text.lowercased()
                {
                    let currIsLower = curr.word.text == curr.word.core
                    let prevIsLower = prev.word.text == prev.word.core
                    if currIsLower && !prevIsLower {
                        out[out.count - 1] = curr
                    }
                    continue
                }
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

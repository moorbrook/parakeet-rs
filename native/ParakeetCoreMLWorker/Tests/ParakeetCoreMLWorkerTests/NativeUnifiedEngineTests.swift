import CoreML
import FluidAudio
import Foundation
import Testing

@testable import ParakeetCoreMLWorker

@Suite("Native Unified mel, iOS 18 MIL upgrade, and overlap merge")
struct NativeUnifiedEngineTests {
    @Test("NativeMelExtractor matches FluidAudio AudioMelSpectrogram + NeMo per_feature norm")
    func nativeMelMatchesReference() throws {
        let native = NativeMelExtractor()
        let reference = AudioMelSpectrogram(
            sampleRate: 16_000,
            nMels: 128,
            nFFT: 512,
            hopLength: 160,
            winLength: 400,
            preemph: 0.97,
            padTo: 0,
            windowPeriodic: false
        )

        // Test short, mid, non-multiple-of-hop, and full-window lengths.
        let cases: [(validCount: Int, windowSamples: Int)] = [
            (0, 32_000),
            (100, 32_000),
            (16_000, 32_000),
            (48_123, 80_000),
            (79_360, 80_000),
            (160_000, 240_000),
        ]

        for testCase in cases {
            var samples = [Float](repeating: 0, count: testCase.validCount)
            for i in 0..<testCase.validCount {
                let t = Float(i) / 16_000.0
                samples[i] =
                    0.35 * sin(2 * .pi * 220 * t)
                    + 0.25 * sin(2 * .pi * 880 * t + 0.4)
                    + 0.15 * cos(2 * .pi * 2_400 * t)
            }

            let totalFrames = testCase.windowSamples / 160 + 1
            let validFrames = min(testCase.validCount / 160, totalFrames)

            // Reference: zero-padded window through AudioMelSpectrogram + per_feature norm.
            var window = [Float](repeating: 0, count: testCase.windowSamples)
            if testCase.validCount > 0 {
                window.replaceSubrange(0..<testCase.validCount, with: samples)
            }
            let refFlat = reference.computeFlatTransposed(
                audio: window,
                lastAudioSample: 0,
                paddingMode: .center,
                expectedFrameCount: totalFrames
            ).mel
            var expected = [Float](repeating: 0, count: 128 * totalFrames)
            if validFrames > 0 {
                let denom = Float(validFrames > 1 ? validFrames - 1 : 1)
                for m in 0..<128 {
                    var mean: Float = 0
                    for t in 0..<validFrames { mean += refFlat[t * 128 + m] }
                    mean /= Float(validFrames)
                    var varSum: Float = 0
                    for t in 0..<validFrames {
                        let d = refFlat[t * 128 + m] - mean
                        varSum += d * d
                    }
                    let std = (varSum / denom).squareRoot() + 1e-5
                    for t in 0..<validFrames {
                        expected[m * totalFrames + t] = (refFlat[t * 128 + m] - mean) / std
                    }
                }
            }

            let (melArray, lenArray) = try samples.withUnsafeBufferPointer { ptr in
                let base = ptr.baseAddress ?? UnsafePointer<Float>(bitPattern: 16)!
                return try native.features(
                    samples: base,
                    validCount: testCase.validCount,
                    windowSamples: testCase.windowSamples
                )
            }

            #expect(lenArray[0].intValue == validFrames)
            #expect(melArray.shape.map(\.intValue) == [1, 128, totalFrames])

            var maxDiff: Float = 0
            melArray.withUnsafeBufferPointer(ofType: Float.self) { actual in
                for i in 0..<expected.count {
                    let diff = abs(actual[i] - expected[i])
                    if diff > maxDiff { maxDiff = diff }
                }
            }
            #expect(
                maxDiff < 1e-3,
                "validCount=\(testCase.validCount) window=\(testCase.windowSamples) maxDiff=\(maxDiff)"
            )
        }
    }

    @Test("Ios18EncoderCache rewrites symmetric ios17 affine dequantize ops across 2D, 3D, and 4D")
    func rewritesIos17SymmetricAffineDequantize() {
        let blob = makeBlob(records: [
            (offset: 64, dataType: 4, bytes: [UInt8](repeating: 0, count: 16)),  // all-zero zp
        ])
        let mil = """
            program(1.0)
            [buildInfo = dict<tensor<string, []>, tensor<string, []>>({})]
            {
                func main<ios17>(tensor<fp32, [1, 128, 201]> mel) {
                        tensor<fp16, [256, 1, 3, 3]> w0 = constexpr_affine_dequantize()[axis = tensor<int32, []>(0), name = tensor<string, []>("w0"), quantized_data = tensor<int8, [256, 1, 3, 3]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(128))), scale = tensor<fp16, [256]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(256))), zero_point = tensor<int8, [256]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
                        tensor<fp16, [1, 8, 128, 51]> w1 = constexpr_affine_dequantize()[axis = tensor<int32, []>(3), name = tensor<string, []>("w1"), quantized_data = tensor<int8, [1, 8, 128, 51]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(512))), scale = tensor<fp16, [51]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(640))), zero_point = tensor<int8, [51]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
                        tensor<fp16, [1024, 4096]> w2 = constexpr_affine_dequantize()[axis = tensor<int32, []>(0), name = tensor<string, []>("w2"), quantized_data = tensor<int8, [1024, 4096]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(768))), scale = tensor<fp16, [1024]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(896))), zero_point = tensor<int8, [1024]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
                    } -> (w2);
            }
            """
        let rewritten = Ios18EncoderCache.rewriteMil(mil, weightBlob: blob)
        #expect(rewritten != nil)
        let text = rewritten ?? ""
        #expect(text.contains("program(1.3)"))
        #expect(text.contains("func main<ios18>"))
        #expect(!text.contains("constexpr_affine_dequantize"))
        #expect(text.contains("scale = tensor<fp16, [256, 1, 1, 1]>"))
        #expect(text.contains("scale = tensor<fp16, [1, 1, 1, 51]>"))
        #expect(text.contains("scale = tensor<fp16, [1024, 1]>"))
    }

    @Test("Ios18EncoderCache refuses rewrite when zero_point is non-zero")
    func refusesNonZeroZeroPoint() {
        var zp = [UInt8](repeating: 0, count: 16)
        zp[7] = 1
        let blob = makeBlob(records: [(offset: 64, dataType: 4, bytes: zp)])
        let mil = """
            program(1.0)
            {
                func main<ios17>(tensor<fp32, [1, 128, 201]> mel) {
                        tensor<fp16, [16, 16]> w0 = constexpr_affine_dequantize()[axis = tensor<int32, []>(0), name = tensor<string, []>("w0"), quantized_data = tensor<int8, [16, 16]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(128))), scale = tensor<fp16, [16]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(256))), zero_point = tensor<int8, [16]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
                    } -> (w0);
            }
            """
        #expect(Ios18EncoderCache.rewriteMil(mil, weightBlob: blob) == nil)
    }

    @Test("Ios18EncoderCache creates and reuses cached overlay without modifying source")
    func cachesOverlayBundleWithoutMutatingSource() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("parakeet-ios18-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let srcBundle = tempRoot.appendingPathComponent("src.mlmodelc", isDirectory: true)
        let cacheRoot = tempRoot.appendingPathComponent("cache", isDirectory: true)
        try FileManager.default.createDirectory(
            at: srcBundle.appendingPathComponent("weights", isDirectory: true),
            withIntermediateDirectories: true
        )
        let blob = makeBlob(records: [
            (offset: 64, dataType: 4, bytes: [UInt8](repeating: 0, count: 16)),
        ])
        let mil = """
            program(1.0)
            {
                func main<ios17>(tensor<fp32, [1, 128, 201]> mel) {
                        tensor<fp16, [16, 16]> w0 = constexpr_affine_dequantize()[axis = tensor<int32, []>(0), name = tensor<string, []>("w0"), quantized_data = tensor<int8, [16, 16]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(128))), scale = tensor<fp16, [16]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(256))), zero_point = tensor<int8, [16]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
                    } -> (w0);
            }
            """
        try blob.write(to: srcBundle.appendingPathComponent("weights/weight.bin"))
        try Data(mil.utf8).write(to: srcBundle.appendingPathComponent("model.mil"))
        try Data([1, 2, 3]).write(to: srcBundle.appendingPathComponent("coremldata.bin"))

        // CPU+ANE leaves original bundle untouched.
        let aneResult = Ios18EncoderCache.prepare(
            bundle: srcBundle, computeUnits: .cpuAndNeuralEngine, cacheRoot: cacheRoot)
        #expect(aneResult.bundleURL == srcBundle)
        #expect(aneResult.isSafeForGPU)

        // CPU+GPU creates an overlay with symlinked weight.bin and rewritten model.mil.
        let first = Ios18EncoderCache.prepare(
            bundle: srcBundle, computeUnits: .cpuAndGPU, cacheRoot: cacheRoot)
        let second = Ios18EncoderCache.prepare(
            bundle: srcBundle, computeUnits: .cpuAndGPU, cacheRoot: cacheRoot)
        #expect(first.bundleURL != srcBundle)
        #expect(first.isSafeForGPU)
        #expect(first == second)

        let rewritten = try String(
            contentsOf: first.bundleURL.appendingPathComponent("model.mil"), encoding: .utf8)
        #expect(rewritten.contains("func main<ios18>"))
        #expect(rewritten.contains("constexpr_blockwise_shift_scale"))

        // Source bundle must remain unmodified.
        let original = try String(
            contentsOf: srcBundle.appendingPathComponent("model.mil"), encoding: .utf8)
        #expect(original == mil)
    }

    @Test("Multi-window whole-word merge passes every audit & review counterexample")
    func mergesOverlapAcrossAllAuditAndReviewCases() {
        let pieces: [String] = [
            "\u{2581}", "\u{2581}the", "\u{2581}qu", "ick", "\u{2581}bro", "wn",
            "\u{2581}fo", "x", "\u{2581}F", "ox", "\u{2581}j", "ump", "s",
            "\u{2581}V", "ery", ",", "\u{2581}v", "\u{2581}go", "od", ".", "\u{2581}No", "\u{2581}no",
            "\u{2581}la", "ter", "\u{2581}wor", "ds", "\u{2581}end",
            "0", "1", "2", "3", "4", "5", "6", "/", "%", "$",
            "\u{2581}we", "\u{2581}can", "\u{2581}not", "\u{2581}now",
            "\u{2581}Go", "\u{2581}all", "\u{2581}a", "ll", "\u{2581}yes", "\u{2581}two",
            "\u{2581}off", "\u{2581}w", "alk", "ing", "ed",
            "\u{2581}ar", "ch", "it", "ect", "ure", "\u{2581}dec", "is", "ion",
            "\u{2581}rec", "ord", "\u{2581}Ar", "\u{2581}De", "c", "\u{2581}Re",
            "\u{2581}u", "nder",
            "\u{2581}for", "\u{2581}For", "\u{2581}wee", "ke", "nd", "\u{2581}I", "ill",
            "er", "if", "y",
            "\u{2581}C", "S", "V", "\u{2581}S", "\u{2581}f", "ile",
            "\u{2581}in", "cl", "us", "\u{2581}to", "\u{2581}ret", "urn", "\u{2581}t",
            "\u{2581}inv", "ited", "\u{2581}Eng", "lish", "\u{2581}su", "pp",
            "\u{2581}dis", "ount", "pe", "at", "\u{2581}P", "le", "ase", "\u{2581}So",
            "\u{2581}do", "\u{2581}per", "ent", "il", "es", "m", "\u{2581}m", "im", "et", "ers",
            "\u{2581}and", "e", "a", "ice", "\u{2581}lea", "ve", "\u{2581}go",
            "-", "+", "\u{2581}set", "day", "not", "ce", "l", "\u{2581}se", "nd",
            "\u{2581}it", "\u{2581}ord", "er",
            "wn", "\u{2581}con", "tin", "ue", "\u{2581}app", "ro", "v", "al",
            "\u{2581}be", "fore", "\u{2581}he", "ight", "*", "=", "_",
            "\u{2581}you", "\u{2581}say", "8", "ach", "ine", "\u{2581}by",
            "\u{2581}any", "one", "\u{2581}yet", "\u{2581}C", "al", "c", "ul",
            "ate", "\u{2581}min", "us", "\u{2581}ent", "\u{2581}at", "\u{2581}ple",
        ]
        var vocab: [Int: String] = [:]
        var idOf: [String: Int] = [:]
        for p in pieces where idOf[p] == nil {
            let id = vocab.count + 1
            vocab[id] = p
            idOf[p] = id
        }
        let starts = NativeUnifiedEngine.makeWordStartTokenIds(vocabulary: vocab)
        let caseMap = NativeUnifiedEngine.makeCaseVariantCanonicalIds(vocabulary: vocab)

        func seq(_ pairs: [(String, Int)]) -> [NativeUnifiedEngine.TokenEmission] {
            pairs.map { .init(token: idOf[$0.0]!, frame: $0.1, confidence: 0.9) }
        }
        func mergeAndInspect(
            _ left: [(String, Int)],
            _ right: [(String, Int)],
            overlapStartFrame: Int? = 162,
            overlapEndFrame: Int? = 187
        ) -> (text: String, frames: [Int]) {
            var merged = NativeUnifiedEngine.mergeChunks(
                seq(left), seq(right),
                frameDuration: 0.08,
                overlapSeconds: 2.0,
                wordStartTokenIds: starts,
                caseVariantIds: caseMap,
                vocabulary: vocab,
                overlapStartFrame: overlapStartFrame,
                overlapEndFrame: overlapEndFrame
            )
            NativeUnifiedEngine.enforceMonotonicFrames(&merged)
            let frames = merged.map(\.frame)
            for i in 1..<frames.count {
                #expect(frames[i] >= frames[i - 1], "frames must be nondecreasing: \(frames)")
            }
            let text = merged.map { vocab[$0.token]! }.joined()
                .replacingOccurrences(of: "\u{2581}", with: " ")
                .trimmingCharacters(in: .whitespaces)
            return (text, frames)
        }
        func mergeAndRender(
            _ left: [(String, Int)],
            _ right: [(String, Int)],
            overlapStartFrame: Int? = 162,
            overlapEndFrame: Int? = 187
        ) -> String {
            mergeAndInspect(
                left, right,
                overlapStartFrame: overlapStartFrame,
                overlapEndFrame: overlapEndFrame
            ).text
        }
        func mergeChunkPair(
            _ left: [(String, Int)],
            _ right: [(String, Int)],
            overlapStartFrame: Int = 162,
            overlapEndFrame: Int = 187
        ) -> String {
            var merged = NativeUnifiedEngine.mergeChunks(
                seq(left), seq(right),
                frameDuration: 0.08,
                overlapSeconds: 2.0,
                wordStartTokenIds: starts,
                caseVariantIds: caseMap,
                vocabulary: vocab,
                overlapStartFrame: overlapStartFrame,
                overlapEndFrame: overlapEndFrame,
                isTruncatedLeftChunk: true
            )
            NativeUnifiedEngine.enforceMonotonicFrames(&merged)
            return merged.map { vocab[$0.token]! }.joined()
                .replacingOccurrences(of: "\u{2581}", with: " ")
                .trimmingCharacters(in: .whitespaces)
        }

        // Standard overlap + case-variant matching (custom window bounds [100, 125))
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}the", 100), ("\u{2581}qu", 105), ("ick", 105),
                    ("\u{2581}bro", 110), ("wn", 110), ("\u{2581}fo", 115), ("x", 115),
                ],
                [
                    ("\u{2581}qu", 106), ("ick", 106), ("\u{2581}bro", 111), ("wn", 111),
                    ("\u{2581}F", 116), ("ox", 116), ("\u{2581}j", 122), ("ump", 122), ("s", 122),
                ],
                overlapStartFrame: 100,
                overlapEndFrame: 125
            ) == "the quick brown fox jumps"
        )

        // N1: single-window repeats survive multi-window merge
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}V", 2), ("ery", 2), (",", 3), ("\u{2581}v", 5), ("ery", 5),
                    ("\u{2581}go", 8), ("od", 8), (".", 9),
                    ("\u{2581}No", 12), (",", 13), ("\u{2581}no", 15),
                    ("\u{2581}la", 170), ("ter", 170), ("\u{2581}wor", 175), ("ds", 175),
                ],
                [
                    ("\u{2581}la", 170), ("ter", 170), ("\u{2581}wor", 175), ("ds", 175),
                    ("\u{2581}end", 185),
                ]
            ) == "Very, very good. No, no later words end"
        )

        // swift-14 & swift-16 (repeat-loss): anchored "No," + right "No, no go" keeps both occurrences
        #expect(
            mergeAndRender(
                [("\u{2581}No", 170), (",", 171)],
                [("\u{2581}No", 170), (",", 171), ("\u{2581}no", 177), ("\u{2581}go", 181)]
            ) == "No, no go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}No", 184), (",", 185)],
                [("\u{2581}No", 184), (",", 185), ("\u{2581}no", 193), ("\u{2581}go", 201)]
            ) == "No, no go"
        )

        // H8: real-audio clipped edge fragments & numeric/date fragments NEVER duplicate!
        // 20s +13: dec (f186) + decision (f187..188) -> decision
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}the", 174), ("\u{2581}ar", 175), ("ch", 175), ("it", 176),
                    ("ect", 176), ("ure", 177), (",", 185), ("\u{2581}dec", 186),
                ],
                [
                    ("\u{2581}the", 175), ("\u{2581}ar", 176), ("ch", 176), ("it", 177),
                    ("ect", 177), ("ure", 178), ("\u{2581}dec", 187), ("is", 188), ("ion", 188),
                    ("\u{2581}rec", 192), ("ord", 193),
                ]
            ) == "the architecture, decision record"
        )
        // 20s +25: CSV + right cut-in V (f169) + file -> CSV file
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}a", 164), ("\u{2581}C", 166), ("S", 167), ("V", 168),
                    ("\u{2581}f", 169), ("ile", 169), ("\u{2581}for", 174),
                ],
                [
                    ("\u{2581}V", 169), ("\u{2581}f", 171), ("ile", 172), ("\u{2581}for", 175),
                ]
            ) == "a CSV file for"
        )
        // LibriSpeech +45: return + cut-in turn (f169) ... supp (f186) + supper (f187) -> return invited the English to a supper
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}in", 165), ("\u{2581}ret", 166), ("urn", 167),
                    ("\u{2581}inv", 171), ("ited", 171), ("\u{2581}the", 176),
                    ("\u{2581}Eng", 177), ("lish", 178), ("\u{2581}to", 183),
                    ("\u{2581}a", 185), ("\u{2581}su", 186), ("pp", 186),
                ],
                [
                    ("\u{2581}t", 169), ("urn", 169),
                    ("\u{2581}inv", 172), ("ited", 173), ("\u{2581}the", 177),
                    ("\u{2581}Eng", 178), ("lish", 178), ("\u{2581}to", 184),
                    ("\u{2581}a", 186), ("\u{2581}su", 187), ("pp", 187), ("er", 188),
                ]
            ) == "in return invited the English to a supper"
        )
        // Quantities +72 (numeric-clip), numeric-frag, date-frag, word-frag-date
        #expect(
            mergeAndRender(
                [("\u{2581}the", 185), ("\u{2581}", 186), ("1", 186)],
                [("\u{2581}the", 185), ("\u{2581}", 187), ("1", 187), ("0", 187), ("%", 189)]
            ) == "the 10%"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}the", 185), ("\u{2581}", 186), ("3", 186)],
                [("\u{2581}the", 185), ("\u{2581}", 187), ("3", 187), (".", 188), ("5", 189)]
            ) == "the 3.5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}the", 185), ("\u{2581}", 186), ("1", 186)],
                [("\u{2581}the", 185), ("\u{2581}", 187), ("1", 187), ("/", 188), ("5", 189)]
            ) == "the 1/5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 169), ("\u{2581}", 186), ("2", 186), ("/", 186)],
                [("\u{2581}we", 170), ("\u{2581}", 187), ("2", 188), ("/", 188), ("6", 188)]
            ) == "we 2/6"
        )
        // n1-long +135 (Ple Please) and +137 (So cut-in)
        #expect(
            mergeAndRender(
                [("\u{2581}the", 176), ("\u{2581}P", 186), ("le", 186)],
                [("\u{2581}the", 176), ("\u{2581}P", 187), ("le", 187), ("ase", 187)]
            ) == "the Please"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}No", 161), (",", 163), ("\u{2581}no", 165), (",", 167), ("\u{2581}do", 169), ("\u{2581}not", 171)],
                [("\u{2581}So", 169), ("\u{2581}do", 171), ("\u{2581}not", 172)]
            ) == "No, no, do not"
        )

        // Astra final A (H8 regression): proximity to cut edge MUST NEVER delete unrelated words/negations
        #expect(
            mergeAndRender(
                [("\u{2581}we", 170), ("\u{2581}can", 180), ("\u{2581}not", 186)],
                [("\u{2581}we", 170), ("\u{2581}can", 180), ("\u{2581}go", 187)]
            ) == "we can not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}not", 186)],
                [("\u{2581}go", 187)]
            ) == "not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 170), ("\u{2581}can", 185), ("\u{2581}not", 186)],
                [("\u{2581}we", 170), ("\u{2581}go", 187)]
            ) == "we can not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 158), ("\u{2581}go", 177), ("\u{2581}now", 182)],
                [("\u{2581}not", 169), ("\u{2581}go", 177), ("\u{2581}now", 182)]
            ) == "we not go now"
        )

        // Astra final B (H9 regression): 20s +39 cut-crossing `for` dedupes; `No,` + `no` at delta 2 preserved
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}C", 174), ("S", 176), ("V", 179),
                    ("\u{2581}f", 182), ("ile", 183), ("\u{2581}for", 186),
                ],
                [
                    ("\u{2581}C", 175), ("S", 177), ("V", 179),
                    ("\u{2581}f", 183), ("ile", 184), ("\u{2581}for", 189),
                    ("\u{2581}in", 190), ("cl", 191), ("us", 191), ("ion", 191),
                ]
            ) == "CSV file for inclusion"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}No", 179), (",", 180)],
                [("\u{2581}we", 164), ("\u{2581}no", 181), ("\u{2581}go", 190)]
            ) == "we No, no go"
        )

        // Astra final C (H10 residual): standalone punctuation group NEVER erases a spoken negation
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}not", 181), ("\u{2581}go", 184)],
                [("\u{2581}we", 164), ("\u{2581}", 181), (".", 181), ("\u{2581}go", 184)]
            ) == "we not go"
        )

        // Astra reverify A/B/C: ALL FIVE reproduced counterexamples!
        // 1. `do@164 not@186` vs `do@164 notice@190..191` -> `do not notice` (prefix well past cut)
        #expect(
            mergeAndRender(
                [("\u{2581}do", 164), ("\u{2581}not", 186)],
                [("\u{2581}do", 164), ("\u{2581}not", 190), ("ice", 191)]
            ) == "do not notice"
        )
        // 2. `we@164 go@177 now@182` vs `not@169 go@177 now@182` -> `we not go now` (not@169 in open gap)
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}go", 177), ("\u{2581}now", 182)],
                [("\u{2581}not", 169), ("\u{2581}go", 177), ("\u{2581}now", 182)]
            ) == "we not go now"
        )
        // 3. `we@164 No@185 ,@186` vs `we@164 no@189 go@193` -> `we No, no go`
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}No", 185), (",", 186)],
                [("\u{2581}we", 164), ("\u{2581}no", 189), ("\u{2581}go", 193)]
            ) == "we No, no go"
        )
        // 4. `we@164 not@181` vs `we@164 ▁@181 .@182 go@182` -> `we not go` (spanning punct cannot bridge into `go`)
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}not", 181)],
                [("\u{2581}we", 164), ("\u{2581}", 181), (".", 182), ("\u{2581}go", 182)]
            ) == "we not go"
        )
        // 5. Saved `n1 +20`: `leave@183 for@186 the@186` vs `leave@184 for@188 the@189 weekend@190` -> `leave for the weekend`
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}lea", 183), ("ve", 183),
                    ("\u{2581}for", 186), ("\u{2581}the", 186),
                ],
                [
                    ("\u{2581}lea", 184), ("ve", 184),
                    ("\u{2581}for", 188), ("\u{2581}the", 189),
                    ("\u{2581}wee", 190), ("ke", 190), ("nd", 191),
                ]
            ) == "leave for the weekend"
        )

        // Astra reverify2 A/B/C:
        // A1. neg/185/187/{0,1,2} & neg/186/187/{0,1,2}: standalone negation `not` before `notice` NEVER disappears
        #expect(
            mergeAndRender(
                [("\u{2581}do", 164), ("\u{2581}not", 185)],
                [("\u{2581}do", 164), ("\u{2581}not", 187), ("ice", 188)]
            ) == "do not notice"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}do", 164), ("\u{2581}not", 185), (",", 185)],
                [("\u{2581}do", 164), ("\u{2581}not", 187), ("ice", 188)]
            ) == "do not, notice"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}do", 164), ("\u{2581}not", 186)],
                [("\u{2581}do", 164), ("\u{2581}not", 187), ("ice", 188)]
            ) == "do not notice"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}do", 164), ("\u{2581}not", 186), (",", 186)],
                [("\u{2581}do", 164), ("\u{2581}not", 187), ("ice", 188)]
            ) == "do not, notice"
        )
        // A2. Real-chunk notify +22/+22.375 & twice +15/+15.375/+16: right-cliff
        // trimming before mergeChunks prevents truncated cut-edge tokens (`to@186`,
        // `can@186`) from corrupting the full continuation in window 1.
        #expect(
            mergeChunkPair(
                [("\u{2581}the", 182), ("\u{2581}off", 183), ("ice", 183), ("\u{2581}to", 186)],
                [("\u{2581}the", 183), ("\u{2581}off", 184), ("ice", 184), ("\u{2581}to", 188), ("day", 189), (".", 194)]
            ) == "the office today."
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}the", 182), ("\u{2581}off", 184), ("ice", 184), ("\u{2581}to", 186)],
                [("\u{2581}the", 183), ("\u{2581}off", 184), ("ice", 185), ("\u{2581}to", 188), ("day", 189), (".", 194)]
            ) == "the office today."
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}No", 177), (",", 179), ("\u{2581}no", 180), (",", 183), ("\u{2581}we", 185), ("\u{2581}can", 186)],
                [("\u{2581}No", 178), (",", 180), ("\u{2581}no", 181), (",", 184), ("\u{2581}we", 187), ("\u{2581}can", 188), ("not", 189), ("\u{2581}go", 192), ("\u{2581}now", 194)]
            ) == "No, no, we cannot go now"
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}No", 178), (",", 179), ("\u{2581}no", 181), (",", 183), ("\u{2581}we", 186), ("\u{2581}can", 186)],
                [("\u{2581}No", 179), (",", 180), ("\u{2581}no", 181), (",", 185), ("\u{2581}we", 187), ("\u{2581}can", 189), ("not", 190), ("\u{2581}go", 192), ("\u{2581}now", 195)]
            ) == "No, no, we cannot go now"
        )
        // A3. Real-chunk turn +39: right-cliff trimming removes the spurious
        // chunk-end `.` word (`Please.@185..186`) before mergeChunks while
        // keeping `mergeChunks` conservative on bare same-case repeats (`go. go`).
        #expect(
            mergeChunkPair(
                [("\u{2581}the", 176), ("\u{2581}con", 177), ("tin", 177), ("ue", 177), (".", 184), ("\u{2581}P", 185), ("le", 185), ("ase", 186), (".", 186)],
                [("\u{2581}the", 176), ("\u{2581}con", 178), ("tin", 178), ("ue", 178), (".", 186), ("\u{2581}P", 188), ("le", 188), ("ase", 189), ("\u{2581}do", 191), ("\u{2581}not", 193)]
            ) == "the continue. Please do not"
        )
        // B1. Saved n1-long +141 & repeat-order +126: cold-start lag on `No, no, do not` keeps exact two `no`s
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}go", 159), ("od", 159), (".", 161), ("\u{2581}No", 165), (",", 167),
                    ("\u{2581}no", 169), (",", 171),
                    ("\u{2581}do", 173), ("\u{2581}not", 175), ("\u{2581}can", 177), ("ce", 178), ("l", 178),
                    ("\u{2581}the", 182), ("\u{2581}ord", 183), ("er", 183),
                ],
                [
                    ("\u{2581}No", 169), ("\u{2581}no", 171),
                    ("\u{2581}do", 174), ("\u{2581}not", 175), ("\u{2581}can", 177), ("ce", 178), ("l", 178),
                    ("\u{2581}the", 182), ("\u{2581}ord", 183), ("er", 183), (".", 190),
                ]
            ) == "good. No, no, do not cancel the order."
        )
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}go", 160), ("od", 160), (".", 162), ("\u{2581}No", 165), (",", 167),
                    ("\u{2581}no", 168), (",", 171),
                    ("\u{2581}do", 172), ("\u{2581}not", 174), ("\u{2581}se", 176), ("nd", 176),
                    ("\u{2581}it", 178), ("\u{2581}to", 180), ("day", 181),
                ],
                [
                    ("\u{2581}No", 169), ("\u{2581}no", 171),
                    ("\u{2581}do", 174), ("\u{2581}not", 175), ("\u{2581}se", 177), ("nd", 177),
                    ("\u{2581}it", 179), ("\u{2581}to", 180), ("day", 181), (".", 187),
                ]
            ) == "good. No, no, do not send it today."
        )
        // B2. Contiguous trailing jump `we@181 No,@185` vs `we@181 no@189 go@193` still preserves both `No,` and `no`
        #expect(
            mergeAndRender(
                [("\u{2581}we", 181), ("\u{2581}No", 185), (",", 186)],
                [("\u{2581}we", 181), ("\u{2581}no", 189), ("\u{2581}go", 193)]
            ) == "we No, no go"
        )
        // C. Standalone operators & currency symbols survive lexical reconciliation (`-`, `%`, `+`, `$`)
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}set", 171)],
                [("\u{2581}we", 164), ("\u{2581}set", 171), ("\u{2581}", 180), ("-", 180), ("\u{2581}", 182), ("5", 182)]
            ) == "we set - 5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}can", 171)],
                [("\u{2581}we", 164), ("\u{2581}can", 171), ("\u{2581}", 180), ("5", 180), ("\u{2581}", 182), ("%", 182), ("\u{2581}off", 190)]
            ) == "we can 5 % off"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}can", 171)],
                [("\u{2581}we", 164), ("\u{2581}can", 171), ("\u{2581}", 175), ("1", 175), ("\u{2581}", 180), ("+", 180), ("\u{2581}", 186), ("2", 186)]
            ) == "we can 1 + 2"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}", 165), ("$", 165), ("\u{2581}", 166), ("5", 166), ("\u{2581}off", 180)],
                [("\u{2581}off", 180), ("\u{2581}now", 192)]
            ) == "we $ 5 off now"
        )
        // Spanning symbol at b > a still never deletes `not` at a
        #expect(
            mergeAndRender(
                [("\u{2581}we", 162), ("\u{2581}not", 181)],
                [("\u{2581}we", 162), ("\u{2581}", 181), ("-", 182), ("\u{2581}go", 182)]
            ) == "we not - go"
        )

        // Astra reverify3 & reverify4 High A/B/C regressions:
        // High A: complete `can@186` + `cancel@188..190` and `to@186` + `town@188..190`
        // survive intact across anchor shifts 0, +1, and +3, while exact cut-edge
        // clipped fragments (`C@185->CSV@186`, `mach@185->machine@186`) still trim.
        for anchorShift in [0, 1, 3] {
            for rightStart in [188, 189, 190] {
                #expect(
                    mergeAndRender(
                        [("\u{2581}and", 176), ("\u{2581}we", 182), ("\u{2581}can", 186)],
                        [
                            ("\u{2581}and", 176), ("\u{2581}we", 182 + anchorShift),
                            ("\u{2581}can", rightStart), ("ce", rightStart + 1), ("l", rightStart + 1),
                            ("\u{2581}the", 193), ("\u{2581}ord", 194), ("er", 195),
                        ]
                    ) == "and we can cancel the order"
                )
                #expect(
                    mergeAndRender(
                        [("\u{2581}and", 176), ("\u{2581}go", 182), ("\u{2581}to", 186)],
                        [
                            ("\u{2581}and", 176), ("\u{2581}go", 182 + anchorShift),
                            ("\u{2581}to", rightStart), ("wn", rightStart + 1),
                        ]
                    ) == "and go to town"
                )
            }
        }
        #expect(
            mergeAndRender(
                [("\u{2581}a", 184), ("\u{2581}C", 185)],
                [("\u{2581}a", 184), ("\u{2581}C", 186), ("S", 188), ("V", 190), ("\u{2581}f", 194), ("ile", 195)]
            ) == "a CSV file"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}the", 184), ("\u{2581}m", 185), ("ach", 185)],
                [("\u{2581}the", 184), ("\u{2581}m", 186), ("ach", 186), ("ine", 186)]
            ) == "the machine"
        )
        // High B1: real chunk right-cliff trimming resolves `turn +39` and `form +27`,
        // while bare `mergeChunks` never collapses intentional same-case `go. go` or `No. no`.
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 177), ("tin", 177), ("ue", 177), (".", 184),
                    ("\u{2581}P", 185), ("le", 185), ("ase", 186), (".", 186),
                ],
                [
                    ("\u{2581}con", 178), ("tin", 178), ("ue", 178), (".", 186),
                    ("\u{2581}P", 188), ("le", 188), ("ase", 189),
                    ("\u{2581}do", 191), ("\u{2581}not", 193),
                ]
            ) == "continue. Please do not"
        )
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}for", 183), ("m", 183), ("al", 183),
                    ("\u{2581}app", 185), ("ro", 186), ("v", 186), ("al", 186), (".", 186),
                ],
                [
                    ("\u{2581}for", 183), ("m", 183), ("al", 183),
                    ("\u{2581}app", 187), ("ro", 188), ("v", 188), ("al", 188),
                    ("\u{2581}be", 194), ("fore", 194),
                ]
            ) == "formal approval before"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}you", 176), ("\u{2581}say", 181), ("\u{2581}go", 185), (".", 186)],
                [("\u{2581}you", 176), ("\u{2581}say", 181), ("\u{2581}go", 188), ("\u{2581}now", 191)]
            ) == "you say go. go now"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 181), ("\u{2581}No", 185), (".", 186)],
                [("\u{2581}we", 181), ("\u{2581}no", 189), ("\u{2581}go", 193)]
            ) == "we No. no go"
        )
        // High B2: numeric/dotted decimal & percentage prefixes (`3.`/`3` -> `3.5`/`3.5mm`,
        // `5` -> `5%`, `decimal/184..190`) NEVER duplicate across cut offsets.
        for rightStart in [188, 189, 190] {
            #expect(
                mergeAndRender(
                    [("\u{2581}set", 174), ("\u{2581}to", 180), ("\u{2581}", 186), ("3", 186), (".", 186)],
                    [("\u{2581}set", 175), ("\u{2581}to", 181), ("\u{2581}", rightStart), ("3", rightStart), (".", rightStart + 1), ("5", rightStart + 2)]
                ) == "set to 3.5"
            )
        }
        #expect(
            mergeAndRender(
                [("\u{2581}he", 176), ("ight", 176), ("\u{2581}to", 179), ("\u{2581}", 181), ("3", 181), (".", 183)],
                [("\u{2581}he", 177), ("ight", 177), ("\u{2581}to", 180), ("\u{2581}", 182), ("3", 182), (".", 184), ("5", 187)]
            ) == "height to 3.5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}he", 180), ("ight", 180), ("\u{2581}to", 184), ("\u{2581}", 185), ("3", 185)],
                [("\u{2581}he", 181), ("ight", 181), ("\u{2581}to", 184), ("\u{2581}", 186), ("3", 186), (".", 188), ("5", 191)]
            ) == "height to 3.5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}by", 184), ("\u{2581}", 185), ("5", 185)],
                [("\u{2581}by", 184), ("\u{2581}", 186), ("5", 186), ("%", 188)]
            ) == "by 5%"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}a", 183), ("\u{2581}", 184), ("3", 184), (".", 186)],
                [("\u{2581}a", 183), ("\u{2581}", 185), ("3", 185), (".", 187), ("5", 190), ("m", 194), ("m", 195)]
            ) == "a 3.5mm"
        )
        // High C: same-frame non-sentence symbol (`-`, `+`, `*`, `/`, `%`, `=`, `$`, `_`)
        // NEVER overwrites `not`, while split vs grouped signed/expression tokens
        // (`set - 5` + `set -5`, `5 %` + `5%`, `8 - 2` + `8-2`) ALWAYS retain the operator.
        for sym in ["-", "+", "*", "/", "%", "=", "$", "_"] {
            #expect(
                mergeAndRender(
                    [("\u{2581}do", 169), ("\u{2581}not", 181), ("\u{2581}can", 184), ("ce", 185), ("l", 185)],
                    [("\u{2581}do", 169), ("\u{2581}", 181), (sym, 181), ("\u{2581}can", 184), ("ce", 185), ("l", 185)]
                ) == "do not cancel"
            )
        }
        #expect(
            mergeAndRender(
                [("\u{2581}", 170), ("-", 170), ("\u{2581}", 171), ("5", 171)],
                [("\u{2581}set", 164), ("\u{2581}", 170), ("-", 170), ("5", 171)]
            ) == "set - 5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}", 170), ("5", 170), ("\u{2581}", 171), ("%", 171)],
                [("\u{2581}set", 164), ("\u{2581}", 170), ("5", 170), ("%", 171)]
            ) == "set 5 %"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}", 170), ("8", 170), ("\u{2581}", 171), ("-", 171), ("\u{2581}", 172), ("2", 172)],
                [("\u{2581}set", 164), ("\u{2581}", 170), ("8", 170), ("-", 171), ("2", 172)]
            ) == "set 8 - 2"
        )
        // Astra reverify5 P1 regressions:
        // A: direct +34.375 (`not@186` before `notify@188`) and test/A1 (`not@186` before `go@187`)
        // MUST keep `not` even on truncated non-final chunks (`isTruncatedLeftChunk: true`).
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 172), ("tin", 172), ("ue", 172), (".", 181),
                    ("\u{2581}P", 183), ("le", 183), ("ase", 183), ("\u{2581}do", 185), ("\u{2581}not", 186),
                ],
                [
                    ("\u{2581}con", 173), ("tin", 174), ("ue", 174), (".", 182),
                    ("\u{2581}P", 184), ("le", 184), ("ase", 184), ("\u{2581}do", 186),
                    ("\u{2581}not", 188), ("if", 190), ("y", 191), ("\u{2581}any", 195), ("one", 196), ("\u{2581}yet", 199),
                ]
            ) == "continue. Please do not notify anyone yet"
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}we", 170), ("\u{2581}can", 180), ("\u{2581}not", 186)],
                [("\u{2581}we", 170), ("\u{2581}can", 180), ("\u{2581}go", 187)]
            ) == "we can not go"
        )
        // B: twono +34.25 and repeat +32 MUST keep exact two `no`s on truncated non-final chunks.
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 172), ("tin", 172), ("ue", 172), (".", 181),
                    ("\u{2581}No", 183), (",", 185), ("\u{2581}no", 186),
                ],
                [
                    ("\u{2581}con", 173), ("tin", 173), ("ue", 174), (".", 181),
                    ("\u{2581}No", 185), (",", 186), ("\u{2581}no", 187), (",", 189),
                    ("\u{2581}lea", 191), ("ve", 191), ("\u{2581}it", 193),
                ]
            ) == "continue. No, no, leave it"
        )
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 170), ("tin", 170), ("ue", 170), (".", 179),
                    ("\u{2581}No", 181), (",", 183), ("\u{2581}no", 184), (",", 185), ("\u{2581}do", 186),
                ],
                [
                    ("\u{2581}con", 171), ("tin", 172), ("ue", 172), (",", 180),
                    ("\u{2581}no", 183), (",", 184), ("\u{2581}no", 186), (",", 188),
                    ("\u{2581}do", 189), ("\u{2581}not", 190), ("\u{2581}se", 192), ("nd", 192),
                ]
            ) == "continue. No, no, do not send"
        )
        // C: shifted split vs grouped numeric/operator expressions (`8 -2` vs `8- 2`,
        // `5 %` vs `5%`, `-5` vs `- 5`, `8 minus 2` vs `8-2`) reconcile atomically.
        let expr82 = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 174), ("8", 174), ("\u{2581}", 175), ("-", 175), ("2", 176), ("\u{2581}now", 183)],
            [("\u{2581}set", 163), ("\u{2581}", 174), ("8", 174), ("-", 174), ("\u{2581}", 176), ("2", 176), ("\u{2581}now", 183)]
        )
        #expect(expr82 == "set 8 -2 now" || expr82 == "set 8- 2 now")
        let pctShift = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 170), ("5", 170), ("\u{2581}", 171), ("%", 171), ("\u{2581}now", 186)],
            [("\u{2581}set", 163), ("\u{2581}", 171), ("5", 171), ("%", 172), ("\u{2581}now", 186)]
        )
        #expect(pctShift == "set 5 % now" || pctShift == "set 5% now")
        let minusShift = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 171), ("-", 171), ("5", 172), ("\u{2581}now", 186)],
            [("\u{2581}set", 163), ("\u{2581}", 170), ("-", 170), ("\u{2581}", 171), ("5", 171), ("\u{2581}now", 186)]
        )
        #expect(minusShift == "set -5 now" || minusShift == "set - 5 now")
        let calcSub = mergeChunkPair(
            [
                ("\u{2581}C", 167), ("al", 167), ("c", 168), ("ul", 168), ("ate", 168),
                ("\u{2581}", 174), ("8", 174), ("\u{2581}min", 176), ("us", 177),
                ("\u{2581}", 181), ("2", 181), ("\u{2581}and", 183), ("\u{2581}ent", 185), ("er", 185),
            ],
            [
                ("\u{2581}C", 170), ("al", 170), ("c", 171), ("ul", 171), ("ate", 171),
                ("\u{2581}", 175), ("8", 175), ("-", 177), ("2", 181),
                ("\u{2581}and", 184), ("\u{2581}ent", 186), ("er", 186),
            ]
        )
        #expect(calcSub == "Calculate 8 minus 2 and enter" || calcSub == "Calculate 8-2 and enter")
        let underscoreShift = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 170), ("_", 170), ("\u{2581}", 171), ("2", 171), ("\u{2581}now", 186)],
            [("\u{2581}set", 163), ("\u{2581}", 171), ("_", 171), ("2", 172), ("\u{2581}now", 186)]
        )
        #expect(underscoreShift == "set _ 2 now" || underscoreShift == "set _2 now")
        #expect(
            mergeChunkPair(
                [("\u{2581}the", 184), ("\u{2581}m", 185), ("ach", 185)],
                [("\u{2581}the", 185), ("\u{2581}m", 187), ("ach", 187), ("ine", 187)]
            ) == "the machine"
        )
        // Astra reverify6 P1 regressions:
        // A1: direct +31.5 / notify +31.5 (`do not@184->185` already anchored + clipped `not@186` of `notify@187`)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 169), ("tin", 170), ("ue", 170), (".", 178),
                    ("\u{2581}P", 180), ("le", 180), ("ase", 180),
                    ("\u{2581}do", 183), ("\u{2581}not", 184), ("\u{2581}not", 186),
                ],
                [
                    ("\u{2581}con", 171), ("tin", 171), ("ue", 171), (",", 179),
                    ("\u{2581}P", 181), ("le", 181), ("ase", 181),
                    ("\u{2581}do", 183), ("\u{2581}not", 185),
                    ("\u{2581}not", 187), ("if", 188), ("y", 188), ("\u{2581}any", 192), ("one", 193),
                ]
            ) == "continue. Please do not notify anyone"
        )
        // A2: twice +17.625 (`we can go.@186` vs `we cannot@191 go@194 now@197`)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}No", 180), (",", 181), ("\u{2581}no", 183), (",", 184),
                    ("\u{2581}we", 185), ("\u{2581}can", 186), ("\u{2581}go", 186), (".", 186),
                ],
                [
                    ("\u{2581}No", 181), (",", 182), ("\u{2581}no", 184), (",", 187),
                    ("\u{2581}we", 190), ("\u{2581}can", 191), ("not", 192),
                    ("\u{2581}go", 194), ("\u{2581}now", 197),
                ]
            ) == "No, no, we cannot go now"
        )
        // B1: repeat +36 & twono +35.25 (sentence-pause `.` on `continue.` before `No`)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 174), ("tin", 174), ("ue", 174), (".", 183),
                    ("\u{2581}No", 185),
                ],
                [
                    ("\u{2581}con", 175), ("tin", 175), ("ue", 175), (".", 183),
                    ("\u{2581}No", 187), (",", 188), ("\u{2581}no", 189), (",", 191), ("\u{2581}do", 193),
                ]
            ) == "continue. No, no, do"
        )
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 173), ("tin", 173), ("ue", 173), (".", 182),
                    ("\u{2581}No", 184), (",", 186),
                ],
                [
                    ("\u{2581}con", 174), ("tin", 174), ("ue", 175), (".", 182),
                    ("\u{2581}No", 186), (",", 187), ("\u{2581}no", 188), (",", 190), ("\u{2581}lea", 192), ("ve", 192),
                ]
            ) == "continue. No, no, leave"
        )
        // B2: punct +3.875 (`$1` -> `$100` currency-prefixed numeric clip)
        #expect(
            mergeAndRender(
                [("\u{2581}at", 182), ("\u{2581}", 184), ("$", 184), ("1", 184)],
                [("\u{2581}at", 183), ("\u{2581}", 185), ("$", 185), ("1", 185), ("0", 187), ("0", 187)]
            ) == "at $100"
        )
        // C1: fresh-subtract +21.25 (`8` + `min@186` vs `8-2@185..191`)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}C", 177), ("al", 177), ("c", 178), ("ul", 178), ("ate", 178),
                    ("\u{2581}", 184), ("8", 184), ("\u{2581}min", 186),
                ],
                [
                    ("\u{2581}C", 178), ("al", 178), ("c", 179), ("ul", 179), ("ate", 179),
                    ("\u{2581}", 185), ("8", 185), ("-", 187), ("2", 191), ("\u{2581}and", 194),
                ]
            ) == "Calculate 8-2 and"
        )
        // C2: 4..6-word compound expressions & shared-char multi-symbol (`-$` vs `$5`)
        let compExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 168), ("5", 168), ("%", 169), ("-", 170), ("2", 171), ("%", 172), ("\u{2581}now", 185)],
            [("\u{2581}set", 163), ("\u{2581}", 167), ("5", 167), ("\u{2581}", 168), ("%", 168), ("\u{2581}", 169), ("-", 169), ("2", 170), ("\u{2581}", 171), ("%", 171), ("\u{2581}now", 185)]
        )
        #expect(compExpr == "set 5%-2% now" || compExpr == "set 5 % -2 % now")
        let lossExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 168), ("-", 168), ("\u{2581}", 169), ("$", 169), ("5", 170), ("\u{2581}now", 185)],
            [("\u{2581}set", 163), ("\u{2581}", 169), ("-", 169), ("$", 170), ("\u{2581}", 171), ("5", 171), ("\u{2581}now", 185)]
        )
        #expect(lossExpr == "set - $5 now" || lossExpr == "set -$ 5 now")
        let diffExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 174), ("8", 174), ("\u{2581}", 175), ("-", 175), ("\u{2581}", 176), ("2", 176), ("-", 177), ("1", 178), ("\u{2581}now", 185)],
            [("\u{2581}set", 163), ("\u{2581}", 173), ("8", 173), ("-", 174), ("2", 175), ("\u{2581}", 176), ("-", 176), ("\u{2581}", 177), ("1", 177), ("\u{2581}now", 185)]
        )
        #expect(diffExpr.replacingOccurrences(of: " ", with: "") == "set8-2-1now")
        let negDiffExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 168), ("-", 168), ("\u{2581}", 169), ("8", 169), ("-", 170), ("2", 171), ("\u{2581}now", 185)],
            [("\u{2581}set", 163), ("\u{2581}", 167), ("-", 167), ("8", 168), ("\u{2581}", 169), ("-", 169), ("\u{2581}", 170), ("2", 170), ("\u{2581}now", 185)]
        )
        #expect(negDiffExpr.replacingOccurrences(of: " ", with: "") == "set-8-2now")
        // Astra reverify7 P1 blockers:
        // A1: notify +28.125 / +31.1875 & notice/216 (`not notify`/`not notif`/`not not` vs `notify`)
        #expect(
            mergeChunkPair(
                [("\u{2581}do", 179), ("\u{2581}not", 181), ("\u{2581}not", 183), ("if", 184), ("y", 184)],
                [("\u{2581}do", 180), ("\u{2581}not", 181), ("if", 184), ("y", 185), ("\u{2581}the", 189)]
            ) == "do not notify the"
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}do", 182), ("\u{2581}not", 184), ("\u{2581}not", 186), ("if", 186)],
                [("\u{2581}do", 183), ("\u{2581}not", 184), ("if", 187), ("y", 188), ("\u{2581}the", 192)]
            ) == "do not notify the"
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}do", 182), ("\u{2581}not", 184), ("\u{2581}not", 186)],
                [("\u{2581}do", 183), ("\u{2581}not", 184), ("if", 187), ("y", 188), ("\u{2581}the", 192)]
            ) == "do not notify the"
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}do", 183), ("\u{2581}not", 185)],
                [("\u{2581}do", 184), ("\u{2581}not", 185), ("if", 188), ("y", 189), ("\u{2581}the", 193)]
            ) == "do not notify the"
        )
        // A2: twice +17.859375 (`we@186 can@186` vs `we@190 cannot@191..192`)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}No", 180), (",", 182), ("\u{2581}no", 183), (",", 185),
                    ("\u{2581}we", 186), ("\u{2581}can", 186),
                ],
                [
                    ("\u{2581}No", 181), ("\u{2581}no", 184), (",", 187),
                    ("\u{2581}we", 190), ("\u{2581}can", 191), ("not", 192), ("\u{2581}go", 195), ("\u{2581}now", 197),
                ]
            ) == "No, no, we cannot go now"
        )
        // B1: repeat +37.09375 (`No,@184->188` shift +4 + `no.@185->191` shift +6)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 175), ("tin", 175), ("ue", 175), (".", 182),
                    ("\u{2581}No", 184), (",", 185), ("\u{2581}no", 185), (".", 186),
                ],
                [
                    ("\u{2581}con", 176), ("tin", 176), ("ue", 176), (".", 184),
                    ("\u{2581}No", 188), (",", 189), ("\u{2581}no", 191), (",", 192), ("\u{2581}do", 194),
                ]
            ) == "continue. No, no, do"
        )
        // B2: repeat/2327 RNNT final-frame stall loop (`no, no, no, no,` all at frame 186)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 174), ("tin", 174), ("ue", 174), (".", 182),
                    ("\u{2581}No", 184), (",", 185), ("\u{2581}no", 186), (",", 186),
                    ("\u{2581}no", 186), (",", 186), ("\u{2581}no", 186), (",", 186),
                    ("\u{2581}no", 186), (",", 186), ("\u{2581}no", 186), (",", 186),
                ],
                [
                    ("\u{2581}con", 175), ("tin", 175), ("ue", 175), (".", 184),
                    ("\u{2581}No", 187), (",", 188), ("\u{2581}no", 190), (",", 192), ("\u{2581}do", 193),
                ]
            ) == "continue. No, no, do"
        )
        // C: regrouped expressions with repeated operands/operators (`$5-$5`, `1+1=2`, `-$5-$2`)
        let priceEqExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 174), ("$", 174), ("5", 174), ("\u{2581}", 176), ("-", 176), ("\u{2581}", 178), ("$", 178), ("5", 178), ("\u{2581}now", 185)],
            [("\u{2581}set", 163), ("\u{2581}", 172), ("$", 172), ("\u{2581}", 173), ("5", 173), ("\u{2581}", 174), ("-", 174), ("\u{2581}", 175), ("$", 175), ("5", 176), ("\u{2581}now", 185)]
        )
        #expect(priceEqExpr.replacingOccurrences(of: " ", with: "") == "set$5-$5now")
        let offsetExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 182), ("1", 182), ("\u{2581}", 183), ("+", 183), ("\u{2581}", 184), ("1", 184), ("\u{2581}", 185), ("=", 185), ("\u{2581}", 186), ("2", 186)],
            [("\u{2581}set", 163), ("\u{2581}", 181), ("1", 181), ("+", 182), ("\u{2581}", 183), ("1", 183), ("\u{2581}", 184), ("=", 184), ("\u{2581}", 185), ("2", 185)]
        )
        #expect(offsetExpr.replacingOccurrences(of: " ", with: "") == "set1+1=2")
        let signedLossExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 170), ("-", 170), ("$", 171), ("\u{2581}", 172), ("5", 172), ("\u{2581}", 173), ("-", 173), ("\u{2581}", 174), ("$", 174), ("\u{2581}", 175), ("2", 175), ("\u{2581}now", 185)],
            [("\u{2581}set", 163), ("\u{2581}", 170), ("-", 170), ("\u{2581}", 171), ("$", 171), ("\u{2581}", 172), ("5", 172), ("\u{2581}", 173), ("-", 173), ("\u{2581}", 174), ("$", 174), ("2", 175), ("\u{2581}now", 185)]
        )
        #expect(signedLossExpr.replacingOccurrences(of: " ", with: "") == "set-$5-$2now")
        // Astra reverify8 P1 blockers:
        // A: direct +31.328125/+31.34375 (`not@184` emitted disjointly before `not@186` collides with `notify@185..188`)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}P", 180), ("le", 180), ("ase", 180),
                    ("\u{2581}do", 183), ("\u{2581}not", 184), ("\u{2581}not", 186),
                ],
                [
                    ("\u{2581}ple", 181), ("ase", 181),
                    ("\u{2581}do", 183), ("\u{2581}not", 185), ("if", 187), ("y", 188), ("\u{2581}any", 192), ("one", 193),
                ]
            ) == "Please do not notify anyone"
        )
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}P", 180), ("le", 180), ("ase", 180),
                    ("\u{2581}do", 183), ("\u{2581}not", 184), ("\u{2581}not", 186),
                ],
                [
                    ("\u{2581}ple", 181), ("ase", 181),
                    ("\u{2581}do", 183), ("\u{2581}not", 187), ("if", 187), ("y", 188), ("\u{2581}any", 192), ("one", 193),
                ]
            ) == "Please do not notify anyone"
        )
        // B1: repeat/2376 & repeat/2051 single-copy final-frame RNNT stall echo (`no.@186` after two anchored `no`s)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 175), ("tin", 175), ("ue", 175), (".", 182),
                    ("\u{2581}No", 184), (",", 186), ("\u{2581}no", 186), (",", 186), ("\u{2581}no", 186), (".", 186),
                ],
                [
                    ("\u{2581}con", 176), ("tin", 176), ("ue", 176), (".", 185),
                    ("\u{2581}No", 188), (",", 189), ("\u{2581}no", 191), (",", 192), ("\u{2581}do", 194),
                ]
            ) == "continue. No, no, do"
        )
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 170), ("tin", 170), ("ue", 170), (".", 179),
                    ("\u{2581}No", 181), (",", 183), ("\u{2581}no", 184), (",", 185), ("\u{2581}no", 186), (".", 186),
                ],
                [
                    ("\u{2581}con", 172), ("tin", 172), ("ue", 172), (",", 180),
                    ("\u{2581}no", 183), (",", 184), ("\u{2581}no", 186), (",", 188), ("\u{2581}do", 189),
                ]
            ) == "continue. No, no, do"
        )
        // B2: repeat/2374/192 (`No,@184->188` shift +4 + `no.@185->192` shift +7)
        #expect(
            mergeChunkPair(
                [
                    ("\u{2581}con", 175), ("tin", 175), ("ue", 175), (".", 182),
                    ("\u{2581}No", 184), (",", 185), ("\u{2581}no", 185), (".", 186),
                ],
                [
                    ("\u{2581}con", 176), ("tin", 176), ("ue", 176), (".", 184),
                    ("\u{2581}No", 188), (",", 189), ("\u{2581}no", 192), (",", 193), ("\u{2581}do", 194),
                ]
            ) == "continue. No, no, do"
        )
        // C1: comma-grouped numeric expressions (`$1,000 - $1,000`) never cross-anchor
        let commaAmountExpr = mergeAndRender(
            [("\u{2581}set", 163), ("\u{2581}", 171), ("$", 171), ("\u{2581}", 172), ("1", 172), (",", 172), ("0", 172), ("0", 172), ("0", 172), ("\u{2581}", 173), ("-", 173), ("\u{2581}", 174), ("$", 174), ("1", 175), (",", 175), ("0", 175), ("0", 175), ("0", 175), ("\u{2581}now", 186)],
            [("\u{2581}set", 163), ("\u{2581}", 171), ("$", 171), ("1", 172), (",", 172), ("0", 172), ("0", 172), ("0", 172), ("\u{2581}", 173), ("-", 173), ("\u{2581}", 174), ("$", 174), ("\u{2581}", 175), ("1", 175), (",", 175), ("0", 175), ("0", 175), ("0", 175), ("\u{2581}now", 186)]
        )
        #expect(commaAmountExpr.replacingOccurrences(of: " ", with: "") == "set$1,000-$1,000now")
        // C2: isolated shifted single-token operator expression (`$5`, `-5`, `5%` at delta 2)
        #expect(
            mergeAndRender(
                [("\u{2581}set", 163), ("\u{2581}", 175), ("$", 175), ("5", 175), ("\u{2581}now", 186)],
                [("\u{2581}set", 163), ("\u{2581}", 173), ("$", 173), ("5", 174), ("\u{2581}now", 186)]
            ) == "set $5 now"
        )
        // Astra reverify9 cut-edge spurious period at 4/6/period & 5/7/period shifts
        #expect(
            mergeChunkPair(
                [("\u{2581}and", 168), ("\u{2581}set", 177), ("\u{2581}", 182), ("$", 182), ("1", 182), (",", 182), ("0", 182), ("0", 182), ("0", 182), (".", 186)],
                [("\u{2581}and", 168), ("\u{2581}set", 181), ("\u{2581}", 188), ("$", 188), ("1", 188), (",", 188), ("0", 188), ("0", 188), ("0", 188), ("\u{2581}now", 191)]
            ) == "and set $1,000 now"
        )
        #expect(
            mergeChunkPair(
                [("\u{2581}and", 168), ("\u{2581}set", 177), ("\u{2581}", 182), ("$", 182), ("5", 182), (".", 186)],
                [("\u{2581}and", 168), ("\u{2581}set", 182), ("\u{2581}", 189), ("$", 189), ("5", 189), ("\u{2581}now", 192)]
            ) == "and set $5 now"
        )

        // Astra final L (M9 regression): adopted punct updates word metadata so leading `.` does not double
        let doublePunctRes = mergeAndInspect(
            [("\u{2581}we", 169), ("\u{2581}can", 171)],
            [(".", 172), ("\u{2581}can", 172), (",", 173), ("\u{2581}go", 181)]
        )
        #expect(doublePunctRes.text == "we can, go")
        #expect(doublePunctRes.frames == [169, 171, 173, 181])

        // H9: distant repeats & intervening words survive with strictly nondecreasing frames
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}no", 168), (",", 169)],
                [("\u{2581}we", 164), ("\u{2581}no", 191), ("\u{2581}go", 197)]
            ) == "we no, no go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}No", 168), (",", 169)],
                [("\u{2581}we", 164), ("\u{2581}no", 191), ("\u{2581}go", 197)]
            ) == "we No, no go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}go", 184)],
                [("\u{2581}we", 164), ("\u{2581}go", 193), ("\u{2581}now", 201)]
            ) == "we go go now"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}No", 170), (",", 171)],
                [("\u{2581}we", 164), ("\u{2581}no", 186), ("\u{2581}no", 193), ("\u{2581}go", 201)]
            ) == "we No, no no go"
        )
        let interruptedRes = mergeAndInspect(
            [("\u{2581}we", 164), ("\u{2581}go", 175)],
            [("\u{2581}we", 164), ("\u{2581}not", 179), ("\u{2581}go", 184)]
        )
        #expect(interruptedRes.text == "we go not go")
        #expect(interruptedRes.frames == [164, 175, 179, 184])
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}go", 179)],
                [("\u{2581}we", 164), ("\u{2581}go", 181)]
            ) == "we go go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}go", 179)],
                [("\u{2581}we", 164), ("\u{2581}go", 180)]
            ) == "we go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}go", 179), ("\u{2581}now", 184)],
                [("\u{2581}go", 181), ("\u{2581}now", 184)]
            ) == "go now"
        )

        // H10: true overlap edges [162, 187) & lexical spans make conflict resolution
        // immune to trailing punctuation (`wrong-edge`, `edge-period`, `cluster-neg`).
        #expect(
            mergeAndRender(
                [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 172), ("\u{2581}go", 177)],
                [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}all", 172), ("\u{2581}go", 177)]
            ) == "we can not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 172), ("\u{2581}go", 177), (".", 185)],
                [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}all", 172), ("\u{2581}go", 177)]
            ) == "we can not go."
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}can", 169), ("\u{2581}not", 173), (".", 181), ("\u{2581}go", 182)],
                [("\u{2581}we", 164), ("\u{2581}can", 169), ("\u{2581}all", 180), ("\u{2581}go", 182)]
            ) == "we can not. all go"
        )

        // M9: leading right closing punctuation consumed in overlap branches too;
        // symbols `$` / `%` never attach; distant leading `.` never moves; duplicate marked `,` dropped.
        #expect(
            mergeAndRender(
                [("\u{2581}we", 169), ("\u{2581}can", 171)],
                [(".", 172), ("\u{2581}Go", 172)]
            ) == "we can. Go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 169), ("\u{2581}can", 171)],
                [(".", 172), ("\u{2581}Go", 173)]
            ) == "we can. Go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 169), ("\u{2581}can", 176)],
                [(".", 165), ("\u{2581}Go", 185)]
            ) == "we can Go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}", 169), ("5", 171)],
                [("$", 170)]
            ) == "5"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 169), ("\u{2581}can", 176)],
                [("%", 163), ("\u{2581}Go", 185)]
            ) == "we can Go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 169), ("\u{2581}can", 176), (".", 177)],
                [("\u{2581}can", 176), ("\u{2581}", 177), (",", 178), ("\u{2581}go", 185)]
            ) == "we can. go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}go", 178), (".", 185)],
                [("\u{2581}we", 164), ("\u{2581}go", 178), (",", 179), ("\u{2581}now", 184)]
            ) == "we go, now"
        )

        // swift-00 / swift-01 / swift-10 / swift-11 / swift-13 / swift-34 (N2 inside-word)
        let s00 = mergeAndRender(
            [("\u{2581}", 168), ("3", 169), (".", 172), ("5", 174)],
            [("\u{2581}", 168), ("4", 169), (".", 172), ("6", 174)]
        )
        #expect(s00 == "3.5")

        let s01 = mergeAndRender(
            [("\u{2581}", 168), ("1", 169), ("/", 172), ("5", 174)],
            [("\u{2581}", 168), ("2", 169), ("/", 172), ("6", 174)]
        )
        #expect(s01 == "1/5")

        let s10 = mergeAndRender(
            [("\u{2581}", 168), ("3", 169), (".", 172), ("5", 174), ("\u{2581}go", 176)],
            [("\u{2581}", 168), ("4", 169), (".", 172), ("6", 174), ("\u{2581}go", 176)]
        )
        #expect(s10 == "3.5 go")

        let s11 = mergeAndRender(
            [("\u{2581}", 168), ("1", 169), ("/", 172), ("5", 174), ("\u{2581}go", 176)],
            [("\u{2581}", 168), ("2", 169), ("/", 172), ("6", 174), ("\u{2581}go", 176)]
        )
        #expect(s11 == "1/5 go")

        let s13 = mergeAndRender(
            [("\u{2581}", 168), ("3", 169), (".", 172), ("5", 174), ("\u{2581}go", 176)],
            [("\u{2581}", 168), ("4", 170), (".", 172), ("6", 174), ("\u{2581}go", 176)]
        )
        #expect(s13 == "3.5 go")

        let s34 = mergeAndRender(
            [("\u{2581}", 168), ("3", 170), ("5", 175)],
            [("\u{2581}", 173), ("4", 174), ("5", 175)]
        )
        #expect(s34 == "35")

        // Real-audio regressions: audio-decision & audio-weekend
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}ar", 163), ("ch", 163), ("it", 164), ("ect", 164), ("ure", 165),
                    (",", 173), ("\u{2581}dec", 174), ("is", 175), ("ion", 175),
                    ("\u{2581}rec", 181), ("ord", 182),
                ],
                [
                    ("\u{2581}Ar", 168), ("ch", 168), ("it", 169), ("ect", 169), ("ure", 170),
                    ("\u{2581}De", 175), ("c", 176), ("is", 176), ("ion", 177),
                    ("\u{2581}Re", 181), ("c", 182), ("ord", 182), ("\u{2581}u", 189), ("nder", 189),
                ]
            ) == "architecture, decision record under"
        )
        #expect(
            mergeAndRender(
                [
                    ("\u{2581}for", 166), ("\u{2581}the", 167),
                    ("\u{2581}wee", 168), ("ke", 168), ("nd", 169), (".", 178),
                    ("\u{2581}I", 180), ("\u{2581}w", 181), ("ill", 181),
                    ("\u{2581}v", 183), ("er", 183), ("if", 183), ("y", 183),
                ],
                [
                    ("\u{2581}For", 169), ("\u{2581}the", 170),
                    ("\u{2581}wee", 171), ("ke", 171), ("nd", 171), (",", 179),
                    ("\u{2581}I", 181), ("\u{2581}w", 182), ("ill", 182),
                    ("\u{2581}v", 183), ("er", 183), ("if", 184), ("y", 184),
                ]
            ) == "for the weekend. I will verify"
        )

        // N4 (swift-03): right punctuation with earlier frame stays in lexical order & monotonic frames
        let s03 = mergeAndInspect(
            [("\u{2581}we", 170), ("\u{2581}can", 176)],
            [("\u{2581}we", 169), ("\u{2581}can", 175), (".", 175), ("\u{2581}Go", 189)]
        )
        #expect(s03.text == "we can. Go")
        #expect(s03.frames == [170, 176, 176, 189])

        // N3 (swift-02, swift-17): never empty and never drops negation
        #expect(mergeAndRender([("\u{2581}no", 180)], [("\u{2581}go", 174)]) == "go no")
        #expect(
            mergeAndRender(
                [("\u{2581}we", 170), ("\u{2581}can", 172), ("\u{2581}not", 177)],
                [("\u{2581}go", 175), ("\u{2581}now", 178)]
            ) == "we can go not now"
        )

        // J1 (swift-04, swift-31, swift-32): exact 1-frame tolerance
        #expect(
            mergeAndRender(
                [("\u{2581}we", 172), ("\u{2581}can", 179)],
                [("\u{2581}can", 180), ("\u{2581}go", 190)]
            ) == "we can go"
        )
        #expect(mergeAndRender([("\u{2581}go", 179)], [("\u{2581}go", 181)]) == "go go")
        #expect(mergeAndRender([("\u{2581}go", 179)], [("\u{2581}go", 182)]) == "go go")

        // J2 (swift-05, swift-20, swift-21, swift-22): adjacent and prefixed disjoint words survive
        #expect(
            mergeAndRender(
                [("\u{2581}we", 164), ("\u{2581}can", 168), ("\u{2581}not", 177)],
                [("\u{2581}we", 165), ("\u{2581}can", 169), ("\u{2581}go", 192)]
            ) == "we can not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 170), ("\u{2581}can", 172), ("\u{2581}not", 175)],
                [("\u{2581}we", 170), ("\u{2581}can", 172), ("\u{2581}go", 176)]
            ) == "we can not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 170), ("\u{2581}can", 172), ("\u{2581}not", 175)],
                [("\u{2581}we", 170), ("\u{2581}can", 172), (",", 173), ("\u{2581}go", 181)]
            ) == "we can not go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}we", 170), ("\u{2581}go", 178), ("\u{2581}now", 183)],
                [("\u{2581}not", 172), ("\u{2581}go", 178), ("\u{2581}now", 183)]
            ) == "we not go now"
        )

        // J3 (swift-06, swift-07, swift-23, swift-24, swift-25): invariant to BPE split on EITHER side
        // with literal expected text assertions (L7).
        let s06 = mergeAndRender(
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 174), ("\u{2581}go", 178), ("\u{2581}now", 182), (".", 183)],
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}all", 168), ("\u{2581}go", 178), ("\u{2581}now", 182), ("\u{2581}yes", 192)]
        )
        let s07 = mergeAndRender(
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 174), ("\u{2581}go", 178), ("\u{2581}now", 182), (".", 183)],
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}a", 168), ("ll", 168), ("\u{2581}go", 178), ("\u{2581}now", 182), ("\u{2581}yes", 192)]
        )
        #expect(s06 == "we can all not go now. yes")
        #expect(s07 == "we can all not go now. yes")

        let s23 = mergeAndRender(
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}all", 175), ("\u{2581}go", 178), ("\u{2581}now", 180)],
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 175), ("\u{2581}go", 178), ("\u{2581}now", 180)]
        )
        let s24 = mergeAndRender(
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}a", 175), ("ll", 175), ("\u{2581}go", 178), ("\u{2581}now", 180)],
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 175), ("\u{2581}go", 178), ("\u{2581}now", 180)]
        )
        #expect(s23 == "we can not go now")
        #expect(s24 == "we can not go now")

        let s25 = mergeAndRender(
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}not", 169), ("\u{2581}all", 175), ("\u{2581}go", 178), ("\u{2581}now", 180)],
            [("\u{2581}we", 163), ("\u{2581}can", 166), ("\u{2581}two", 175), ("\u{2581}go", 178), ("\u{2581}now", 180)]
        )
        #expect(s25 == "we can not two go now")

        // J4 (swift-08): equal-length run tie-break picks frame-aligned seam-closest copy
        #expect(
            mergeAndRender(
                [("\u{2581}go", 164), ("\u{2581}now", 167), ("\u{2581}go", 173), ("\u{2581}now", 176)],
                [("\u{2581}go", 173), ("\u{2581}now", 176), ("\u{2581}yes", 190)]
            ) == "go now go now yes"
        )

        // J5 + fragment-fallback (swift-09, swift-28, swift-36): unanchored right fragments dropped
        #expect(
            mergeAndRender(
                [("\u{2581}w", 170), ("alk", 171), ("ing", 172)],
                [("alk", 171), ("ed", 172)]
            ) == "walking"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}w", 170), ("alk", 171), ("ing", 172)],
                [("ed", 174), ("\u{2581}go", 180)]
            ) == "walking go"
        )
        #expect(
            mergeAndRender(
                [("\u{2581}w", 170), ("alk", 171), ("ing", 172)],
                [("ed", 173)]
            ) == "walking"
        )
    }

    private func makeBlob(records: [(offset: Int, dataType: UInt32, bytes: [UInt8])]) -> Data {
        var data = Data(count: 1024)
        var nextDataOffset = 512
        for rec in records {
            let needed = nextDataOffset + rec.bytes.count
            if data.count < needed { data.count = needed }
            data.withUnsafeMutableBytes { raw in
                let p = raw.baseAddress! + rec.offset
                p.storeBytes(of: UInt32(0xDEAD_BEEF), toByteOffset: 0, as: UInt32.self)
                p.storeBytes(of: rec.dataType, toByteOffset: 4, as: UInt32.self)
                p.storeBytes(of: UInt64(rec.bytes.count), toByteOffset: 8, as: UInt64.self)
                p.storeBytes(of: UInt64(nextDataOffset), toByteOffset: 16, as: UInt64.self)
            }
            data.replaceSubrange(nextDataOffset..<(nextDataOffset + rec.bytes.count), with: rec.bytes)
            nextDataOffset = (nextDataOffset + rec.bytes.count + 63) & ~63
        }
        return data
    }
}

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
            var refFlat = reference.computeFlatTransposed(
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

    @Test("Multi-window merge deduplicates overlapping tokens and collapses case-only seam duplicates")
    func mergesOverlapAndCollapsesSeamDuplicates() {
        let vocab: [Int: String] = [
            1: "\u{2581}the",
            2: "\u{2581}quick",
            3: "\u{2581}brown",
            4: "\u{2581}fox",
            5: "\u{2581}Fox",
            6: "\u{2581}jumps",
        ]
        let safe = NativeUnifiedEngine.makeSpliceSafeTokenIds(vocabulary: vocab)
        let caseMap = NativeUnifiedEngine.makeCaseVariantCanonicalIds(vocabulary: vocab)

        let left = [
            NativeUnifiedEngine.TokenEmission(token: 1, frame: 100, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 2, frame: 105, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 3, frame: 110, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 4, frame: 115, confidence: 0.9),
        ]
        let right = [
            NativeUnifiedEngine.TokenEmission(token: 2, frame: 106, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 3, frame: 111, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 5, frame: 116, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 6, frame: 122, confidence: 0.9),
        ]

        let merged = NativeUnifiedEngine.mergeChunks(
            left, right,
            frameDuration: 0.08,
            overlapSeconds: 2.0,
            spliceSafeTokenIds: safe,
            caseVariantIds: caseMap
        )
        #expect(merged.map(\.token) == [1, 2, 3, 4, 6])

        // Case-only seam duplicate ("Fox fox") collapses to lowercase "fox".
        let duplicated = [
            NativeUnifiedEngine.TokenEmission(token: 3, frame: 110, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 5, frame: 115, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 4, frame: 117, confidence: 0.9),
            NativeUnifiedEngine.TokenEmission(token: 6, frame: 122, confidence: 0.9),
        ]
        let collapsed = NativeUnifiedEngine.collapseSeamWordDuplicates(
            duplicated, vocabulary: vocab, overlapFrames: 25)
        #expect(collapsed.map(\.token) == [3, 4, 6])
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

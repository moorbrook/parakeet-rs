import CoreML
import CryptoKit
import FluidAudio
import Foundation
import Testing

@testable import ParakeetCoreMLWorker

/// Replays Core ML's own outputs through the native prediction network and
/// joint.
///
/// The fixture holds inputs and the outputs the compiled models returned for
/// them, captured by `scripts/capture-rnnt-parity.py`; the models themselves
/// are 600 M parameters and are not checked in, so the weights come from the
/// installed model directory and the suite skips when it is absent.
///
/// The tolerances are not slack. Core ML's CPU `lstm` accumulates its recurrent
/// product in fp16 and this accumulates in fp32, so the two cannot agree
/// bit-for-bit in either direction; the capture script measures the gap and
/// writes it into the fixture. What the test pins is that the gap stays where
/// it was measured, which is what would break if a gate were misordered, a bias
/// dropped, or an fp16 rounding lost.
@Suite("Native RNNT decode loop against captured Core ML outputs")
struct NativeRnntDecoderTests {
    private struct Fixture: Decodable {
        struct Step: Decodable {
            let token: Int
            let hIn: String
            let cIn: String
            let decoder: String
            let hOut: String
            let cOut: String
        }

        struct JointCase: Decodable {
            let encoderStep: String
            let decoderStep: String
            let tokenId: Int
            let tokenProb: Float
        }

        let gateOrder: String
        let layers: Int
        let hidden: Int
        let encoderDim: Int
        let vocabulary: Int
        let stepTolerance: Float
        let probabilityTolerance: Float
        let decoderWeightsSha256: String
        let jointWeightsSha256: String
        let decoderSteps: [Step]
        let jointCases: [JointCase]
        /// Encoder frames built to emit from a freshly reset decoder, for the
        /// loop-level test.
        let loopFrames: [String]
    }

    /// Base64 little-endian fp16, widened. Every fixture value crossed an fp16
    /// tensor boundary in the compiled program, so nothing is lost by it.
    private static func unpack(_ encoded: String) throws -> [Float] {
        let data = try #require(Data(base64Encoded: encoded))
        return data.withUnsafeBytes { raw in
            (0..<(raw.count / MemoryLayout<Float16>.size)).map {
                Float(raw.loadUnaligned(fromByteOffset: $0 * 2, as: Float16.self))
            }
        }
    }

    /// Whether these tests should run at all.
    ///
    /// The models are 600 M parameters and are not checked in, so a machine
    /// without them skips — visibly, as a skipped test rather than a green one
    /// that asserted nothing. `PARAKEET_MODEL_DIR` is different: naming a
    /// directory is a claim that it holds the models, so a wrong one runs and
    /// fails instead of quietly skipping.
    static var modelsAvailable: Bool {
        ProcessInfo.processInfo.environment["PARAKEET_MODEL_DIR"] != nil
            || installedModelDirectory != nil
    }

    /// The directory to load from, or nil when the environment named one that
    /// does not hold the models.
    static var modelDirectory: URL? {
        if let override = ProcessInfo.processInfo.environment["PARAKEET_MODEL_DIR"] {
            let directory = URL(fileURLWithPath: override, isDirectory: true)
            return holdsModels(directory) ? directory : nil
        }
        return installedModelDirectory
    }

    private static var installedModelDirectory: URL? {
        guard
            let support = FileManager.default.urls(
                for: .applicationSupportDirectory, in: .userDomainMask
            ).first
        else { return nil }
        let directory = support
            .appendingPathComponent("com.parakeet.rs/models/coreml", isDirectory: true)
            .appendingPathComponent("parakeet-unified-en-0.6b", isDirectory: true)
        return holdsModels(directory) ? directory : nil
    }

    private static func holdsModels(_ directory: URL) -> Bool {
        FileManager.default.fileExists(
            atPath: directory.appendingPathComponent("parakeet_unified_decoder.mlmodelc").path)
    }

    private static func fixture() throws -> Fixture {
        let url = try #require(
            Bundle.module.url(forResource: "rnnt-parity", withExtension: "json"))
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Fixture.self, from: Data(contentsOf: url))
    }

    /// The weights the capture was taken from, so a model swap fails as a
    /// stale capture rather than as an unexplained tolerance number.
    private static func expectFixtureMatchesWeights(
        _ fixture: Fixture, in directory: URL
    ) throws {
        for (bundle, expected) in [
            ("parakeet_unified_decoder.mlmodelc", fixture.decoderWeightsSha256),
            ("parakeet_unified_joint_decision_single_step.mlmodelc", fixture.jointWeightsSha256),
        ] {
            let blob = try Data(
                contentsOf: directory.appendingPathComponent(bundle)
                    .appendingPathComponent("weights/weight.bin"),
                options: .mappedIfSafe
            )
            let digest = SHA256.hash(data: blob).map { String(format: "%02x", $0) }.joined()
            #expect(
                digest == expected,
                "capture is stale: \(bundle) hashes \(digest), the fixture was taken from \(expected); regenerate with scripts/capture-rnnt-parity.py")
        }
    }

    @Test(
        "the prediction network reproduces every captured decoder step",
        .enabled(if: NativeRnntDecoderTests.modelsAvailable))
    func predictionNetworkMatchesCapture() throws {
        let directory = try #require(
            Self.modelDirectory,
            "PARAKEET_MODEL_DIR does not hold parakeet_unified_decoder.mlmodelc")
        let fixture = try Self.fixture()
        try Self.expectFixtureMatchesWeights(fixture, in: directory)
        #expect(fixture.gateOrder == "ifog")
        let network = try RnntPredictionNetwork(
            bundle: directory.appendingPathComponent("parakeet_unified_decoder.mlmodelc"),
            layers: fixture.layers,
            hidden: fixture.hidden
        )
        #expect(network.vocabulary == fixture.vocabulary)

        for (index, step) in fixture.decoderSteps.enumerated() {
            let result = network.step(
                token: step.token,
                hidden: try Self.unpack(step.hIn),
                cell: try Self.unpack(step.cIn)
            )
            let expectedOutput = try Self.unpack(step.decoder)
            let expectedHidden = try Self.unpack(step.hOut)
            let expectedCell = try Self.unpack(step.cOut)
            #expect(result.output.count == expectedOutput.count)
            for (produced, expected) in [
                (result.output, expectedOutput),
                (result.hidden, expectedHidden),
                (result.cell, expectedCell),
            ] {
                let worst = zip(produced, expected).map { abs($0 - $1) }.max() ?? 0
                #expect(
                    worst <= fixture.stepTolerance,
                    "step \(index) differs by \(worst), over \(fixture.stepTolerance)")
            }
        }
    }

    @Test("the capture starts where a reset decoder does")
    func captureStartsFromTheDecodersOwnStartingPoint() throws {
        let fixture = try Self.fixture()
        let first = try #require(fixture.decoderSteps.first)
        // Blank token, zero state. If `reset()` ever handed out something else
        // the fixture would be measuring a trajectory the decoder never takes.
        #expect(first.token == fixture.vocabulary - 1)
        #expect(try Self.unpack(first.hIn).allSatisfy { $0 == 0 })
        #expect(try Self.unpack(first.cIn).allSatisfy { $0 == 0 })
    }

    @Test(
        "reset returns the decoder to the state it was constructed in",
        .enabled(if: NativeRnntDecoderTests.modelsAvailable))
    func resetRestoresTheStartingState() throws {
        let directory = try #require(
            Self.modelDirectory,
            "PARAKEET_MODEL_DIR does not hold parakeet_unified_decoder.mlmodelc")
        let config = UnifiedConfig()
        let decoder = try NativeRnntDecoder(modelDirectory: directory, config: config)
        // The frames are built to make the joint emit; what the test pins is
        // that a second pass after `reset()` retraces the first exactly.
        // Without the reset the carried LSTM state changes what the joint
        // decides, so this fails if `reset()` misses either state tensor or the
        // last token.
        let fixture = try Self.fixture()
        let steps = try fixture.loopFrames.map { try Self.unpack($0) }
        #expect(steps.count > 1)
        let frames = steps.count
        let encoded = try Self.encoderOutput(steps, dimension: decoder.encoderDimension)
        let first = try decoder.decode(
            encoded: encoded, frameRange: 0..<frames, globalFrameOffset: 0)
        let carried = try decoder.decode(
            encoded: encoded, frameRange: 0..<frames, globalFrameOffset: 0)
        try decoder.reset()
        let afterReset = try decoder.decode(
            encoded: encoded, frameRange: 0..<frames, globalFrameOffset: 0)

        #expect(!first.isEmpty, "the fixture input must make the loop emit something")
        #expect(first.map(\.token) == afterReset.map(\.token))
        #expect(first.map(\.frame) == afterReset.map(\.frame))
        #expect(
            first.map(\.token) != carried.map(\.token),
            "a second pass without reset must not retrace the first, or this proves nothing")
    }

    @Test(
        "a frame range past the encoder output is refused",
        .enabled(if: NativeRnntDecoderTests.modelsAvailable))
    func frameRangePastTheEncoderOutputThrows() throws {
        let directory = try #require(
            Self.modelDirectory,
            "PARAKEET_MODEL_DIR does not hold parakeet_unified_decoder.mlmodelc")
        let joint = try RnntJointNetwork(
            bundle: directory.appendingPathComponent(
                "parakeet_unified_joint_decision_single_step.mlmodelc"))
        let fixture = try Self.fixture()
        let frames = try fixture.loopFrames.prefix(2).map { try Self.unpack($0) }
        let encoded = try Self.encoderOutput(frames, dimension: joint.encoderDimension)
        // The caller derives the range from the encoder's reported length, so
        // this is the shape of a disagreement between those two, not of a
        // caller bug the decoder can absorb.
        #expect(throws: RnntJointNetwork.ProjectionError.self) {
            _ = try joint.projectEncoder(encoded, frameRange: 0..<(frames.count + 1))
        }
        #expect(throws: Never.self) {
            _ = try joint.projectEncoder(encoded, frameRange: 0..<frames.count)
        }
    }

    @Test(
        "no frame emits more symbols than the per-frame cap allows",
        .enabled(if: NativeRnntDecoderTests.modelsAvailable))
    func symbolCapForcesTheFrameToAdvance() throws {
        let directory = try #require(
            Self.modelDirectory,
            "PARAKEET_MODEL_DIR does not hold parakeet_unified_decoder.mlmodelc")
        let fixture = try Self.fixture()
        // One frame, repeated, built to separate a token from blank strongly
        // enough that the joint keeps choosing it as the prediction state moves
        // under it. Without the cap the loop would not leave the frame.
        let frame = try Self.unpack(try #require(fixture.loopFrames.first))
        let frames = Array(repeating: frame, count: 3)
        let config = UnifiedConfig()
        let decoder = try NativeRnntDecoder(modelDirectory: directory, config: config)
        let encoded = try Self.encoderOutput(frames, dimension: decoder.encoderDimension)
        let emissions = try decoder.decode(
            encoded: encoded, frameRange: 0..<frames.count, globalFrameOffset: 0)

        var perFrame: [Int: Int] = [:]
        for emission in emissions { perFrame[emission.frame, default: 0] += 1 }
        #expect(!perFrame.isEmpty, "the frames must emit for the cap to mean anything")
        for (frame, count) in perFrame {
            #expect(
                count <= config.maxSymbolsPerFrame,
                "frame \(frame) emitted \(count) symbols, cap is \(config.maxSymbolsPerFrame)")
        }
        #expect(
            perFrame.values.contains(config.maxSymbolsPerFrame),
            "no frame reached the cap, so this exercises the break on blank instead")
    }

    /// Frames laid out as the `[1, D, T]` encoder output the decoder reads.
    private static func encoderOutput(
        _ frames: [[Float]], dimension: Int
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(
            shape: [1, NSNumber(value: dimension), NSNumber(value: frames.count)],
            dataType: .float32)
        for (time, frame) in frames.enumerated() {
            #expect(frame.count == dimension)
            for channel in 0..<dimension {
                array[channel * frames.count + time] = NSNumber(value: frame[channel])
            }
        }
        return array
    }

    @Test(
        "the joint picks the same token as the compiled model",
        .enabled(if: NativeRnntDecoderTests.modelsAvailable))
    func jointMatchesCapture() throws {
        let directory = try #require(
            Self.modelDirectory,
            "PARAKEET_MODEL_DIR does not hold parakeet_unified_decoder.mlmodelc")
        let fixture = try Self.fixture()
        try Self.expectFixtureMatchesWeights(fixture, in: directory)
        let joint = try RnntJointNetwork(
            bundle: directory.appendingPathComponent(
                "parakeet_unified_joint_decision_single_step.mlmodelc"))
        #expect(joint.encoderDimension == fixture.encoderDim)
        #expect(joint.vocabulary == fixture.vocabulary)

        for (index, testCase) in fixture.jointCases.enumerated() {
            let encoderStep = try Self.unpack(testCase.encoderStep)
            let decoderStep = try Self.unpack(testCase.decoderStep)
            let projected = try joint.projectEncoder(
                Self.multiArray(encoderStep), frameRange: 0..<1)
            let decision = joint.decide(
                encoderProjection: projected.frame(0),
                decoderProjection: joint.projectDecoder(decoderStep),
                blankIndex: fixture.vocabulary - 1
            )
            #expect(
                decision.token == testCase.tokenId,
                "case \(index) chose \(decision.token), captured \(testCase.tokenId)")
            if decision.token != fixture.vocabulary - 1 {
                // Confidence only: FluidAudio carries this out as a token
                // timing's confidence and nothing reads it back. It inherits
                // the logits' fp16-against-fp32 gap through the softmax.
                #expect(abs(decision.probability - testCase.tokenProb)
                    <= fixture.probabilityTolerance)
            }
        }
        let emitting = fixture.jointCases.filter { $0.tokenId != fixture.vocabulary - 1 }
        #expect(
            emitting.count >= fixture.jointCases.count / 2,
            "a corpus of blanks would not exercise the argmax or the probability")
    }

    @Test("quantized matvec produces bit-identical output across thread counts and non-multiple-of-4 rows")
    func quantizedMatvecIsDeterministicAcrossThreadCounts() {
        let rows = 1025
        let segCols = 70 // non-multiple of 16 to exercise scalar tail alongside NEON
        let first: [Float16] = (0..<(rows * segCols)).map { idx in
            Float16(sin(Double(idx) * 0.13) * 0.5)
        }
        let second: [Float16] = (0..<(rows * segCols)).map { idx in
            Float16(cos(Double(idx) * 0.07) * 0.5)
        }
        let matrix = QuantizedRowMatrix(interleavingRowsOf: first, second, rows: rows)
        let vector: [Float] = (0..<(2 * segCols)).map { Float(sin(Double($0) * 0.19)) }
        let bias: [Float] = (0..<rows).map { Float($0) * 0.001 - 0.5 }

        var single = [Float](repeating: 0, count: rows)
        var multi = [Float](repeating: 0, count: rows)
        vector.withUnsafeBufferPointer { vPtr in
            bias.withUnsafeBufferPointer { bPtr in
                single.withUnsafeMutableBufferPointer { oPtr in
                    matrix.multiply(
                        vector: vPtr.baseAddress!, bias: bPtr.baseAddress!, into: oPtr.baseAddress!,
                        chunks: 1)
                }
                multi.withUnsafeMutableBufferPointer { oPtr in
                    matrix.multiply(
                        vector: vPtr.baseAddress!, bias: bPtr.baseAddress!, into: oPtr.baseAddress!,
                        chunks: 3)
                }
            }
        }
        #expect(single == multi)
    }

    /// One encoder frame in the `[1, D, T]` layout the encoder produces.
    private static func multiArray(_ values: [Float]) throws -> MLMultiArray {
        let array = try MLMultiArray(
            shape: [1, NSNumber(value: values.count), 1], dataType: .float32)
        for (index, value) in values.enumerated() {
            array[index] = NSNumber(value: value)
        }
        return array
    }
}

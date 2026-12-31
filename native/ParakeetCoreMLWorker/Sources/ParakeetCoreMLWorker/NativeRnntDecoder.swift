import Accelerate
import CoreML
import FluidAudio
import Foundation
import ParakeetRnntKernels

/// The greedy RNNT decode loop, run natively instead of through Core ML.
///
/// FluidAudio's `UnifiedRnntDecoder` issues one `decoderModel.prediction` per
/// emitted token and one `jointDecisionModel.prediction` per frame plus one per
/// token. This runs the same two programs directly on the weights read out of
/// those `.mlmodelc` bundles, with:
/// - precomputed layer-0 `W_ih · embed[token] + b_0` table (eliminates 25% of
///   LSTM weight reads and skips `W_hh · 0` on reset steps);
/// - zero-allocation ping-pong state and scratch buffers across the decode loop;
/// - 4-row unrolled NEON kernels over a persistent pthread pool (active only
///   during `decode()`, parked at 0% CPU between utterances);
/// - fused C joint decision (`relu(fp16(enc + dec))`, matvec, sparse bias,
///   first-index-wins argmax, softmax only on emission).
final class NativeRnntDecoder {
    private let prediction: RnntPredictionNetwork
    private let joint: RnntJointNetwork
    private let blankIndex: Int
    private let maximumSymbolsPerFrame: Int

    private var activeHidden: [Float]
    private var activeCell: [Float]
    private var nextHidden: [Float]
    private var nextCell: [Float]
    private var lastToken: Int

    // Reusable per-decoder scratch buffers (zero heap allocations in decode()).
    private var stepOutput: [Float]
    private var stepProjection: [Float]
    private var predictionScratch: RnntPredictionNetwork.Scratch
    private var jointLogits: [Float]
    private var jointShifted: [Float]
    private var biasTokens: [Int32] = []
    private var biasBoosts: [Float] = []

    /// The user's custom vocabulary, or nil when there is none. Read once per
    /// window in `reset()` so a mid-utterance change cannot split one decode
    /// between two graphs.
    private let biasStore: ContextBiasStore?
    private var contextGraph: ContextGraph?
    private var contextState: ContextGraph.Node?

    /// Shared, immutable weights. Bucketed encoders mean several
    /// `UnifiedAsrManager` instances over one model directory, and each would
    /// otherwise hold its own weight copy.
    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cache: [String: (RnntPredictionNetwork, RnntJointNetwork)] = [:]

    /// Row slices the LSTM gate product splits across. Default 3 keeps the
    /// active threads inside the 5-core Super cluster on M5 Pro without
    /// barrier contention against background macOS work.
    static let concurrency = NativeRnntDecoder.threadCount("PARAKEET_RNNT_THREADS", default: 3)

    /// Row slices the joint projections split across on the persistent worker pool.
    static let jointConcurrency = NativeRnntDecoder.threadCount(
        "PARAKEET_RNNT_JOINT_THREADS", default: 3)

    private static func threadCount(_ variable: String, default fallback: Int) -> Int {
        if let raw = ProcessInfo.processInfo.environment[variable],
            let value = Int(raw), value >= 1
        {
            return value
        }
        return fallback
    }

    init(modelDirectory: URL, config: UnifiedConfig, bias: ContextBiasStore? = nil) throws {
        biasStore = bias
        let key = modelDirectory.standardizedFileURL.path
        Self.cacheLock.lock()
        let cached = Self.cache[key]
        Self.cacheLock.unlock()
        if let cached {
            (prediction, joint) = cached
        } else {
            let loaded = (
                try RnntPredictionNetwork(
                    bundle: modelDirectory.appendingPathComponent(
                        ModelNames.ParakeetUnified.decoderFile),
                    layers: config.decoderLayers,
                    hidden: config.decoderHidden
                ),
                try RnntJointNetwork(
                    bundle: modelDirectory.appendingPathComponent(
                        ModelNames.ParakeetUnified.jointDecisionFile)
                )
            )
            Self.cacheLock.lock()
            Self.cache[key] = loaded
            Self.cacheLock.unlock()
            (prediction, joint) = loaded
        }
        guard prediction.vocabulary == joint.vocabulary,
            prediction.hidden == joint.decoderDimension
        else {
            throw MilWeightBlob.LoadError.shapeMismatch(
                "prediction network against joint",
                [prediction.vocabulary, prediction.hidden],
                [joint.vocabulary, joint.decoderDimension]
            )
        }
        blankIndex = config.blankIdx
        maximumSymbolsPerFrame = config.maxSymbolsPerFrame
        let stateCount = config.decoderLayers * config.decoderHidden
        activeHidden = [Float](repeating: 0, count: stateCount)
        activeCell = [Float](repeating: 0, count: stateCount)
        nextHidden = [Float](repeating: 0, count: stateCount)
        nextCell = [Float](repeating: 0, count: stateCount)
        lastToken = config.blankIdx

        stepOutput = [Float](repeating: 0, count: config.decoderHidden)
        stepProjection = [Float](repeating: 0, count: joint.decoderDimension)
        predictionScratch = RnntPredictionNetwork.Scratch(hidden: config.decoderHidden)
        jointLogits = [Float](repeating: 0, count: joint.vocabulary)
        jointShifted = [Float](repeating: 0, count: joint.vocabulary)
    }

    /// The encoder width this decoder was built for, so a mismatched encoder
    /// output is caught before it is read as one.
    var encoderDimension: Int { joint.encoderDimension }
}

extension NativeRnntDecoder: UnifiedRnntDecoding {
    func reset() throws {
        activeHidden.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        activeCell.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        lastToken = blankIndex
        contextGraph = biasStore?.graph
        contextState = contextGraph?.root
        refreshContextBias()
    }

    private func refreshContextBias() {
        biasTokens.removeAll(keepingCapacity: true)
        biasBoosts.removeAll(keepingCapacity: true)
        guard let contextGraph, let state = contextState else { return }
        for entry in contextGraph.bias(from: state) {
            biasTokens.append(Int32(entry.token))
            biasBoosts.append(entry.boost)
        }
    }

    func decode(
        encoded: MLMultiArray,
        frameRange: Range<Int>,
        globalFrameOffset: Int
    ) throws -> [UnifiedRnntEmission] {
        let poolThreads = max(Self.concurrency, Self.jointConcurrency)
        parakeet_rnnt_pool_enter(poolThreads)
        defer { parakeet_rnnt_pool_leave() }

        let projected = try joint.projectEncoder(encoded, frameRange: frameRange)

        var currentToken = lastToken
        var emissions: [UnifiedRnntEmission] = []
        emissions.reserveCapacity(frameRange.count)

        // Every window re-derives this first step so native and Core ML arms
        // report identical step counts for the frame identity invariant.
        runPredictionStep(token: currentToken)

        for frame in frameRange {
            let encoderProjection = projected.frame(frame - frameRange.lowerBound)
            for _ in 0..<maximumSymbolsPerFrame {
                let decision = runJointDecide(encoderProjection: encoderProjection)
                if decision.token == blankIndex { break }
                emissions.append(
                    UnifiedRnntEmission(
                        token: decision.token,
                        frame: globalFrameOffset + frame,
                        prob: decision.probability
                    )
                )
                currentToken = decision.token
                swap(&activeHidden, &nextHidden)
                swap(&activeCell, &nextCell)
                if let contextGraph, let state = contextState {
                    contextState = contextGraph.advance(from: state, token: decision.token)
                    refreshContextBias()
                }
                runPredictionStep(token: currentToken)
            }
        }

        lastToken = currentToken
        return emissions
    }

    private func runPredictionStep(token: Int) {
        let start = StageProfiler.shared.nativeStart()
        prediction.stepInto(
            token: token,
            hiddenIn: activeHidden,
            cellIn: activeCell,
            hiddenOut: &nextHidden,
            cellOut: &nextCell,
            output: &stepOutput,
            scratch: &predictionScratch
        )
        joint.projectDecoderInto(stepOutput, into: &stepProjection)
        StageProfiler.shared.recordNative(.nativeDecoder, since: start)
    }

    private func runJointDecide(
        encoderProjection: UnsafePointer<Float>
    ) -> RnntJointNetwork.Decision {
        let start = StageProfiler.shared.nativeStart()
        let decision = joint.decideFast(
            encoderProjection: encoderProjection,
            decoderProjection: stepProjection,
            blankIndex: blankIndex,
            biasTokens: biasTokens,
            biasBoosts: biasBoosts,
            logits: &jointLogits,
            shifted: &jointShifted
        )
        StageProfiler.shared.recordNative(.nativeJoint, since: start)
        return decision
    }
}

// MARK: - Prediction network

/// The embedding gather and two-layer LSTM of `parakeet_unified_decoder`.
final class RnntPredictionNetwork {
    struct Step {
        let output: [Float]
        let hidden: [Float]
        let cell: [Float]
    }

    struct Scratch {
        var input: [Float]
        var gateValues: [Float]
        var work: [Float]

        init(hidden: Int) {
            input = [Float](repeating: 0, count: 2 * hidden)
            gateValues = [Float](repeating: 0, count: 4 * hidden)
            work = [Float](repeating: 0, count: 3 * hidden)
        }
    }

    let layers: Int
    let hidden: Int
    let vocabulary: Int

    /// Precomputed `W_ih[0] · embed[token] + bias[0]` for every token:
    /// `[vocabulary, 4 * hidden]` in fp32 (~10.5 MB; only 10 KB touched per token).
    /// Eliminates layer-0 `W_ih` (3.28 MB) from every prediction step.
    private let layer0TokenBias: [Float]
    /// Layer-0 recurrent weights `W_hh[0]`: `[4 * hidden, hidden]`.
    private let layer0Hidden: QuantizedRowMatrix
    /// Subsequent layers' interleaved `[W_ih | W_hh]`: `[4 * hidden, 2 * hidden]`.
    private let upperGates: [QuantizedRowMatrix]
    private let upperBiases: [[Float]]

    init(bundle: URL, layers: Int, hidden: Int) throws {
        precondition(layers >= 1 && layers <= 2 && hidden >= 1)
        let blob = try MilWeightBlob(bundle: bundle)
        self.layers = layers
        self.hidden = hidden

        let embeddingShape = try blob.shape("module_prediction_embed_weight_to_fp16")
        guard embeddingShape.count == 2, embeddingShape[1] == hidden else {
            throw MilWeightBlob.LoadError.shapeMismatch(
                "module_prediction_embed_weight_to_fp16", embeddingShape, [-1, hidden])
        }
        let vocabSize = embeddingShape[0]
        vocabulary = vocabSize
        let embedding = try blob.fp32(
            "module_prediction_embed_weight_to_fp16", shape: embeddingShape)

        let gateWidth = 4 * hidden
        // Layer 0: precompute `embed [V, H] x W_ih0^T [H, 4H] + bias0 [4H]`.
        let wIh0 = try blob.fp32("concat_1_to_fp16", shape: [gateWidth, hidden])
        let wHh0 = try blob.fp16("concat_2_to_fp16", shape: [gateWidth, hidden])
        let bias0 = try blob.fp32("concat_0_to_fp16", shape: [gateWidth])

        var precomputed = [Float](repeating: 0, count: vocabSize * gateWidth)
        embedding.withUnsafeBufferPointer { embPtr in
            wIh0.withUnsafeBufferPointer { wPtr in
                precomputed.withUnsafeMutableBufferPointer { outPtr in
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        Int32(vocabSize), Int32(gateWidth), Int32(hidden),
                        1.0, embPtr.baseAddress!, Int32(hidden),
                        wPtr.baseAddress!, Int32(hidden),
                        0.0, outPtr.baseAddress!, Int32(gateWidth)
                    )
                }
            }
        }
        bias0.withUnsafeBufferPointer { bPtr in
            precomputed.withUnsafeMutableBufferPointer { outPtr in
                let base = outPtr.baseAddress!
                for token in 0..<vocabSize {
                    let row = base + token * gateWidth
                    vDSP_vadd(row, 1, bPtr.baseAddress!, 1, row, 1, vDSP_Length(gateWidth))
                }
            }
        }
        self.layer0TokenBias = precomputed
        self.layer0Hidden = QuantizedRowMatrix(
            rows: gateWidth, columns: hidden, values: wHh0)

        var upperGates: [QuantizedRowMatrix] = []
        var upperBiases: [[Float]] = []
        let specs = [(0, 1, 2), (3, 4, 5)]
        for (biasIndex, inputIndex, hiddenIndex) in specs.dropFirst().prefix(max(layers - 1, 0)) {
            let inputWeights = try blob.fp16(
                "concat_\(inputIndex)_to_fp16", shape: [gateWidth, hidden])
            let hiddenWeights = try blob.fp16(
                "concat_\(hiddenIndex)_to_fp16", shape: [gateWidth, hidden])
            upperGates.append(
                QuantizedRowMatrix(
                    interleavingRowsOf: inputWeights,
                    hiddenWeights,
                    rows: gateWidth
                ))
            upperBiases.append(
                try blob.fp32("concat_\(biasIndex)_to_fp16", shape: [gateWidth]))
        }
        self.upperGates = upperGates
        self.upperBiases = upperBiases
    }

    /// Convenience allocating step used by unit tests.
    func step(token: Int, hidden state: [Float], cell: [Float]) -> Step {
        var scratch = Scratch(hidden: hidden)
        var newHidden = state
        var newCell = cell
        var output = [Float](repeating: 0, count: hidden)
        stepInto(
            token: token,
            hiddenIn: state,
            cellIn: cell,
            hiddenOut: &newHidden,
            cellOut: &newCell,
            output: &output,
            scratch: &scratch
        )
        return Step(output: output, hidden: newHidden, cell: newCell)
    }

    /// Zero-allocation `(token, h, c)` step writing into caller-owned buffers.
    func stepInto(
        token: Int,
        hiddenIn: [Float],
        cellIn: [Float],
        hiddenOut: inout [Float],
        cellOut: inout [Float],
        output: inout [Float],
        scratch: inout Scratch
    ) {
        precondition(token >= 0 && token < vocabulary)
        let size = hidden
        let gateWidth = 4 * size

        // Copy prior cell state for in-place `c' = f*c + i*g`.
        cellIn.withUnsafeBufferPointer { src in
            cellOut.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src.baseAddress!, count: layers * size)
            }
        }

        // Layer 0: `W_hh[0] · h_0 + precomputed[token]`.
        hiddenIn.withUnsafeBufferPointer { hPtr in
            layer0TokenBias.withUnsafeBufferPointer { tokenBias in
                scratch.gateValues.withUnsafeMutableBufferPointer { outPtr in
                    let rowBias = tokenBias.baseAddress! + token * gateWidth
                    // Check if h_0 is all zeros (reset state) to skip W_hh0 matvec completely.
                    var h0AbsMax: Float = 0
                    vDSP_maxmgv(hPtr.baseAddress!, 1, &h0AbsMax, vDSP_Length(size))
                    if h0AbsMax == 0 {
                        outPtr.baseAddress!.update(from: rowBias, count: gateWidth)
                        roundToFloat16(outPtr.baseAddress!, count: gateWidth)
                    } else {
                        layer0Hidden.multiply(
                            vector: hPtr.baseAddress!,
                            bias: rowBias,
                            into: outPtr.baseAddress!,
                            chunks: NativeRnntDecoder.concurrency
                        )
                    }
                }
            }
        }
        Self.applyGates(
            gateValues: &scratch.gateValues,
            scratch: &scratch.work,
            size: size,
            cell: &cellOut,
            hidden: &hiddenOut,
            offset: 0
        )

        // Upper layers (layer 1): `[x = h_{l-1}', h_l]` against interleaved `[W_ih | W_hh]`.
        for upperIdx in 0..<upperGates.count {
            let layer = upperIdx + 1
            let offset = layer * size
            let prevOffset = (layer - 1) * size
            hiddenOut.withUnsafeBufferPointer { prevH in
                hiddenIn.withUnsafeBufferPointer { curH in
                    scratch.input.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: prevH.baseAddress! + prevOffset, count: size)
                        dst.baseAddress!.advanced(by: size).update(
                            from: curH.baseAddress! + offset, count: size)
                    }
                }
            }
            scratch.input.withUnsafeBufferPointer { vector in
                upperBiases[upperIdx].withUnsafeBufferPointer { bias in
                    scratch.gateValues.withUnsafeMutableBufferPointer { out in
                        upperGates[upperIdx].multiply(
                            vector: vector.baseAddress!,
                            bias: bias.baseAddress!,
                            into: out.baseAddress!,
                            chunks: NativeRnntDecoder.concurrency
                        )
                    }
                }
            }
            Self.applyGates(
                gateValues: &scratch.gateValues,
                scratch: &scratch.work,
                size: size,
                cell: &cellOut,
                hidden: &hiddenOut,
                offset: offset
            )
        }

        let lastOffset = (layers - 1) * size
        hiddenOut.withUnsafeBufferPointer { src in
            output.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src.baseAddress! + lastOffset, count: size)
            }
        }
    }

    /// `i, f, o = sigmoid(gates)`, `g = tanh(gates)`, then the cell and hidden
    /// updates, each rounded to fp16 as the compiled program's tensors are.
    private static func applyGates(
        gateValues: inout [Float],
        scratch: inout [Float],
        size: Int,
        cell: inout [Float],
        hidden: inout [Float],
        offset: Int
    ) {
        var count = Int32(3 * size)
        gateValues.withUnsafeMutableBufferPointer { gates in
            scratch.withUnsafeMutableBufferPointer { temporary in
                var negativeOne: Float = -1
                vDSP_vsmul(gates.baseAddress!, 1, &negativeOne, temporary.baseAddress!, 1,
                    vDSP_Length(3 * size))
                vvexpf(temporary.baseAddress!, temporary.baseAddress!, &count)
                var one: Float = 1
                vDSP_vsadd(temporary.baseAddress!, 1, &one, temporary.baseAddress!, 1,
                    vDSP_Length(3 * size))
                vvrecf(gates.baseAddress!, temporary.baseAddress!, &count)
                var cellCount = Int32(size)
                vvtanhf(
                    gates.baseAddress! + 3 * size, gates.baseAddress! + 3 * size, &cellCount)
            }
        }
        gateValues.withUnsafeBufferPointer { gates in
            let inputGate = gates.baseAddress!
            let forgetGate = inputGate + size
            let outputGate = inputGate + 2 * size
            let cellGate = inputGate + 3 * size
            cell.withUnsafeMutableBufferPointer { cellState in
                hidden.withUnsafeMutableBufferPointer { hiddenState in
                    scratch.withUnsafeMutableBufferPointer { temporary in
                        let target = cellState.baseAddress! + offset
                        vDSP_vmul(forgetGate, 1, target, 1, temporary.baseAddress!, 1,
                            vDSP_Length(size))
                        vDSP_vma(inputGate, 1, cellGate, 1, temporary.baseAddress!, 1, target, 1,
                            vDSP_Length(size))
                        roundToFloat16(target, count: size)
                        var tanhCount = Int32(size)
                        vvtanhf(temporary.baseAddress!, target, &tanhCount)
                        vDSP_vmul(outputGate, 1, temporary.baseAddress!, 1,
                            hiddenState.baseAddress! + offset, 1, vDSP_Length(size))
                        roundToFloat16(hiddenState.baseAddress! + offset, count: size)
                    }
                }
            }
        }
    }
}

// MARK: - Joint decision

/// The three projections and argmax of
/// `parakeet_unified_joint_decision_single_step`.
final class RnntJointNetwork {
    struct Decision {
        let token: Int
        let probability: Float
    }

    final class ProjectedFrames {
        let frames: Int
        let stride: Int
        private let storage: UnsafeMutablePointer<Float>

        init(frames: Int, stride: Int) {
            self.frames = frames
            self.stride = stride
            storage = UnsafeMutablePointer<Float>.allocate(capacity: max(frames * stride, 1))
            storage.initialize(repeating: 0, count: max(frames * stride, 1))
        }

        deinit {
            storage.deinitialize(count: max(frames * stride, 1))
            storage.deallocate()
        }

        var buffer: UnsafeMutablePointer<Float> { storage }

        func frame(_ index: Int) -> UnsafePointer<Float> {
            UnsafePointer(storage + index * stride)
        }
    }

    let encoderDimension: Int
    let decoderDimension: Int
    let vocabulary: Int

    private let encoderWeights: [Float]
    private let encoderBias: [Float]
    private let decoderProjection: QuantizedRowMatrix
    private let decoderBias: [Float]
    private let outputProjection: QuantizedRowMatrix
    private let outputBias: [Float]

    init(bundle: URL) throws {
        let blob = try MilWeightBlob(bundle: bundle)
        let encoderShape = try blob.shape("joint_module_enc_weight_to_fp16")
        let outputShape = try blob.shape("joint_module_joint_net_2_weight_to_fp16")
        guard encoderShape.count == 2, outputShape.count == 2, encoderShape[0] == outputShape[1]
        else {
            throw MilWeightBlob.LoadError.shapeMismatch(
                "joint projections", encoderShape + outputShape, [])
        }
        decoderDimension = encoderShape[0]
        encoderDimension = encoderShape[1]
        vocabulary = outputShape[0]
        encoderWeights = try blob.fp32(
            "joint_module_enc_weight_to_fp16", shape: [decoderDimension, encoderDimension])
        encoderBias = try blob.fp32("joint_module_enc_bias_to_fp16", shape: [decoderDimension])
        decoderProjection = QuantizedRowMatrix(
            rows: decoderDimension,
            columns: decoderDimension,
            values: try blob.fp16(
                "joint_module_pred_weight_to_fp16",
                shape: [decoderDimension, decoderDimension])
        )
        decoderBias = try blob.fp32("joint_module_pred_bias_to_fp16", shape: [decoderDimension])
        outputProjection = QuantizedRowMatrix(
            rows: vocabulary,
            columns: decoderDimension,
            values: try blob.fp16(
                "joint_module_joint_net_2_weight_to_fp16", shape: [vocabulary, decoderDimension])
        )
        outputBias = try blob.fp32("joint_module_joint_net_2_bias_to_fp16", shape: [vocabulary])
    }

    enum ProjectionError: LocalizedError {
        case unexpectedEncoderShape([Int])
        case frameRangeOutOfBounds(Range<Int>, Int)

        var errorDescription: String? {
            switch self {
            case .unexpectedEncoderShape(let shape):
                "encoder output has shape \(shape), which this joint cannot project"
            case .frameRangeOutOfBounds(let range, let frames):
                "frames \(range) were asked of an encoder output holding \(frames)"
            }
        }
    }

    func projectEncoder(_ encoded: MLMultiArray, frameRange: Range<Int>) throws -> ProjectedFrames {
        let shape = encoded.shape.map(\.intValue)
        guard shape.count == 3, shape[1] == encoderDimension, encoded.dataType == .float32 else {
            throw ProjectionError.unexpectedEncoderShape(shape)
        }
        guard frameRange.lowerBound >= 0, frameRange.upperBound <= shape[2] else {
            throw ProjectionError.frameRangeOutOfBounds(frameRange, shape[2])
        }
        let frames = frameRange.count
        let projected = ProjectedFrames(frames: frames, stride: decoderDimension)
        guard frames > 0 else { return projected }

        let channelStride = encoded.strides[1].intValue
        let timeStride = encoded.strides[2].intValue
        var packed = [Float](repeating: 0, count: encoderDimension * frames)
        encoded.withUnsafeBufferPointer(ofType: Float.self) { source in
            let base = source.baseAddress!
            packed.withUnsafeMutableBufferPointer { destination in
                for channel in 0..<encoderDimension {
                    let row = destination.baseAddress! + channel * frames
                    let column = base + channel * channelStride
                    if timeStride == 1 {
                        row.update(from: column + frameRange.lowerBound, count: frames)
                    } else {
                        for index in 0..<frames {
                            row[index] = column[(frameRange.lowerBound + index) * timeStride]
                        }
                    }
                }
            }
        }
        packed.withUnsafeMutableBufferPointer {
            roundToFloat16($0.baseAddress!, count: $0.count)
        }

        packed.withUnsafeBufferPointer { input in
            encoderWeights.withUnsafeBufferPointer { weights in
                cblas_sgemm(
                    CblasRowMajor, CblasTrans, CblasTrans,
                    Int32(frames), Int32(decoderDimension), Int32(encoderDimension),
                    1, input.baseAddress!, Int32(frames),
                    weights.baseAddress!, Int32(encoderDimension),
                    0, projected.buffer, Int32(decoderDimension))
            }
        }
        encoderBias.withUnsafeBufferPointer { bias in
            for frame in 0..<frames {
                let row = projected.buffer + frame * decoderDimension
                vDSP_vadd(row, 1, bias.baseAddress!, 1, row, 1, vDSP_Length(decoderDimension))
                roundToFloat16(row, count: decoderDimension)
            }
        }
        return projected
    }

    func projectDecoder(_ decoderOutput: [Float]) -> [Float] {
        var projected = [Float](repeating: 0, count: decoderDimension)
        projectDecoderInto(decoderOutput, into: &projected)
        return projected
    }

    func projectDecoderInto(_ decoderOutput: [Float], into projected: inout [Float]) {
        decoderOutput.withUnsafeBufferPointer { vector in
            decoderBias.withUnsafeBufferPointer { bias in
                projected.withUnsafeMutableBufferPointer { output in
                    decoderProjection.multiply(
                        vector: vector.baseAddress!,
                        bias: bias.baseAddress!,
                        into: output.baseAddress!,
                        chunks: NativeRnntDecoder.jointConcurrency
                    )
                }
            }
        }
    }

    /// Convenience allocating decision used by unit tests.
    func decide(
        encoderProjection: UnsafePointer<Float>,
        decoderProjection: [Float],
        blankIndex: Int,
        bias: [ContextGraph.BiasEntry] = []
    ) -> Decision {
        var logits = [Float](repeating: 0, count: vocabulary)
        var shifted = [Float](repeating: 0, count: vocabulary)
        let tokens = bias.map { Int32($0.token) }
        let boosts = bias.map(\.boost)
        return decideFast(
            encoderProjection: encoderProjection,
            decoderProjection: decoderProjection,
            blankIndex: blankIndex,
            biasTokens: tokens,
            biasBoosts: boosts,
            logits: &logits,
            shifted: &shifted
        )
    }

    func decideFast(
        encoderProjection: UnsafePointer<Float>,
        decoderProjection: [Float],
        blankIndex: Int,
        biasTokens: [Int32],
        biasBoosts: [Float],
        logits: inout [Float],
        shifted: inout [Float]
    ) -> Decision {
        var maxLogit: Float = 0
        let token = Int(
            decoderProjection.withUnsafeBufferPointer { decPtr in
                outputBias.withUnsafeBufferPointer { biasPtr in
                    logits.withUnsafeMutableBufferPointer { logitPtr in
                        biasTokens.withUnsafeBufferPointer { tokPtr in
                            biasBoosts.withUnsafeBufferPointer { boostPtr in
                                parakeet_rnnt_joint_decide_q8(
                                    encoderProjection,
                                    decPtr.baseAddress!,
                                    outputProjection.rawQ8,
                                    outputProjection.rawScales,
                                    biasPtr.baseAddress!,
                                    logitPtr.baseAddress!,
                                    vocabulary,
                                    decoderDimension,
                                    Int32(blankIndex),
                                    tokPtr.baseAddress,
                                    boostPtr.baseAddress,
                                    biasTokens.count,
                                    NativeRnntDecoder.jointConcurrency,
                                    &maxLogit
                                )
                            }
                        }
                    }
                }
            }
        )
        guard token != blankIndex else { return Decision(token: token, probability: 0) }

        var negatedBest = -maxLogit
        var total: Float = 0
        logits.withUnsafeBufferPointer { src in
            shifted.withUnsafeMutableBufferPointer { dst in
                vDSP_vsadd(
                    src.baseAddress!, 1, &negatedBest, dst.baseAddress!, 1,
                    vDSP_Length(vocabulary))
                var count = Int32(vocabulary)
                vvexpf(dst.baseAddress!, dst.baseAddress!, &count)
                vDSP_sve(dst.baseAddress!, 1, &total, vDSP_Length(vocabulary))
            }
        }
        return Decision(token: token, probability: Float(Float16(shifted[token] / total)))
    }
}

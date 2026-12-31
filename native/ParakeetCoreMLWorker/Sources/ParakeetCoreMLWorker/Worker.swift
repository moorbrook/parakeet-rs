import CoreML
import FluidAudio
import Foundation

private let protocolMagic = Data([0x50, 0x52, 0x4b, 0x54]) // "PRKT"
/// Control frame carrying the user's custom vocabulary. A separate magic
/// rather than a protocol version bump: the audio frame is unchanged, and a
/// worker that does not know this frame refuses it by magic instead of
/// misreading a sample rate.
private let vocabularyMagic = Data([0x50, 0x52, 0x4b, 0x56]) // "PRKV"
/// A vocabulary of 500 terms is already flagged as large by the app; this is
/// the structural cap on a length read off the wire.
private let maximumVocabularyBytes = 1 << 20
private let protocolVersion: UInt32 = 1
private let requestHeaderBytes = 16
private let maximumAudioSeconds: UInt64 = 30 * 60
private let maximumLongRegimeSeconds: UInt32 = 60
private let maximumResponseBytes = 4 * 1024 * 1024

enum WorkerError: LocalizedError {
    case invalidArgument(String)
    case truncatedRequest
    case invalidMagic
    case unsupportedVersion(UInt32)
    case invalidSampleRate(UInt32)
    case invalidSampleCount(UInt32)
    case oversizedResponse(Int)
    case oversizedVocabulary(Int)
    case malformedVocabulary(String)
    case vocabularyNeedsNativeRnnt
    case vocabularyNeedsUnified

    var errorDescription: String? {
        switch self {
        case .invalidArgument(let message): message
        case .truncatedRequest: "request ended before the declared audio payload"
        case .invalidMagic: "request magic is not PRKT"
        case .unsupportedVersion(let version): "unsupported protocol version \(version)"
        case .invalidSampleRate(let rate): "invalid sample rate \(rate)"
        case .invalidSampleCount(let count): "invalid sample count \(count)"
        case .oversizedResponse(let bytes): "response is too large (\(bytes) bytes)"
        case .oversizedVocabulary(let bytes):
            "vocabulary payload is too large (\(bytes) bytes, limit \(maximumVocabularyBytes))"
        case .malformedVocabulary(let reason): "malformed vocabulary request: \(reason)"
        case .vocabularyNeedsNativeRnnt:
            "contextual vocabulary needs --rnnt-engine native; the CoreML decode loop "
                + "has no biasing hook and would silently ignore it"
        case .vocabularyNeedsUnified:
            "contextual vocabulary needs --model-variant unified; the TDT decode loop "
                + "has no biasing hook and would silently ignore it"
        }
    }
}

private struct WorkerOptions {
    let modelDirectory: URL?
    let modelRoot: URL?
    let modelVariant: ModelVariant
    /// How many long-form chunks the TDT path may decode at once. FluidAudio
    /// defaults to 4; this worker defaults to 1 because a dictation utterance
    /// is decoded on its own and only audio past 15 s is chunked at all, and
    /// because concurrent dispatch makes the stage profiler's timeline stop
    /// being a partition. Raise it to measure the parallel arm deliberately.
    let tdtChunkConcurrency: Int
    /// Where TDT's decoder and joint run. FluidAudio's TDT loader puts them on
    /// the configuration's units (CPU+ANE here) while the Unified loader pins
    /// them CPU-only, so an arm that pins them separates that placement
    /// difference from the K=64 top-K outputs `JointDecisionv3` also computes.
    /// `nil` keeps FluidAudio's own behaviour. The encoder is unaffected.
    let tdtDecodeComputeUnits: MLComputeUnits?
    let shortComputeUnits: MLComputeUnits
    let longComputeUnits: MLComputeUnits
    let longRegimeSeconds: UInt32
    let emitStageTimings: Bool
    /// Run the RNNT prediction network and joint natively instead of through a
    /// CoreML dispatch per step. On by default; the CoreML path stays reachable
    /// so the two can be compared on the same build.
    let nativeRnnt: Bool
    /// Short-window encoder buckets: `nil` means discover them in the model
    /// directory, an empty array disables them, and an explicit list is used
    /// verbatim.
    let encoderBuckets: [Int]?

    static func parse(_ arguments: [String]) throws -> Self {
        var modelDirectory: URL?
        var modelRoot: URL?
        var modelVariant: ModelVariant = .unified
        var tdtChunkConcurrency = 1
        var tdtDecodeComputeUnits: MLComputeUnits?
        var shortComputeUnits: MLComputeUnits = .cpuAndNeuralEngine
        var longComputeUnits: MLComputeUnits = .cpuAndNeuralEngine
        var longRegimeSeconds: UInt32 = 8
        var emitStageTimings = false
        var nativeRnnt = true
        var encoderBuckets: [Int]?
        var index = 0
        while index < arguments.count {
            switch arguments[index] {
            case "--model-dir":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument("--model-dir needs a path")
                }
                modelDirectory = URL(fileURLWithPath: arguments[index], isDirectory: true)
            case "--model-root":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument("--model-root needs a path")
                }
                modelRoot = URL(fileURLWithPath: arguments[index], isDirectory: true)
            case "--model-variant":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument("--model-variant needs a name")
                }
                modelVariant = try ModelVariant.parse(arguments[index])
            case "--tdt-chunk-concurrency":
                index += 1
                guard index < arguments.count,
                    let count = Int(arguments[index]), (1...16).contains(count)
                else {
                    throw WorkerError.invalidArgument(
                        "--tdt-chunk-concurrency must be between 1 and 16"
                    )
                }
                tdtChunkConcurrency = count
            case "--tdt-decode-compute-units":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument(
                        "--tdt-decode-compute-units needs a name"
                    )
                }
                tdtDecodeComputeUnits = try parseComputeUnits(arguments[index])
            case "--compute-units":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument("--compute-units needs a name")
                }
                let computeUnits = try parseComputeUnits(arguments[index])
                shortComputeUnits = computeUnits
                longComputeUnits = computeUnits
            case "--short-compute-units":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument("--short-compute-units needs a name")
                }
                shortComputeUnits = try parseComputeUnits(arguments[index])
            case "--long-compute-units":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument("--long-compute-units needs a name")
                }
                longComputeUnits = try parseComputeUnits(arguments[index])
            case "--long-regime-seconds":
                index += 1
                guard index < arguments.count,
                    let seconds = UInt32(arguments[index]),
                    (1...maximumLongRegimeSeconds).contains(seconds)
                else {
                    throw WorkerError.invalidArgument(
                        "--long-regime-seconds must be between 1 and 60"
                    )
                }
                longRegimeSeconds = seconds
            case "--encoder-buckets":
                index += 1
                guard index < arguments.count else {
                    throw WorkerError.invalidArgument(
                        "--encoder-buckets needs auto, none, or a comma-separated list of seconds"
                    )
                }
                encoderBuckets = try parseEncoderBuckets(arguments[index])
            case "--emit-stage-timings":
                emitStageTimings = true
            case "--rnnt-engine":
                index += 1
                guard index < arguments.count,
                    ["native", "coreml"].contains(arguments[index])
                else {
                    throw WorkerError.invalidArgument("--rnnt-engine must be native or coreml")
                }
                nativeRnnt = arguments[index] == "native"
            case "-h", "--help":
                let usage =
                    "usage: parakeet-coreml-worker [--model-dir DIR | --model-root DIR] "
                    + "[--model-variant unified|tdt-v3] [--tdt-chunk-concurrency N] "
                    + "[--tdt-decode-compute-units NAME] "
                    + "[--compute-units NAME | --short-compute-units NAME "
                    + "--long-compute-units NAME --long-regime-seconds N] "
                    + "[--encoder-buckets auto|none|N,N,...] [--rnnt-engine native|coreml] "
                    + "[--emit-stage-timings]\n"
                FileHandle.standardError.write(
                    Data(usage.utf8)
                )
                Foundation.exit(0)
            default:
                throw WorkerError.invalidArgument("unknown argument: \(arguments[index])")
            }
            index += 1
        }
        guard modelDirectory == nil || modelRoot == nil else {
            throw WorkerError.invalidArgument("--model-dir and --model-root are mutually exclusive")
        }
        // `--model-root` hands the directory to FluidAudio's downloader, which
        // resolves against mutable `main`. The Unified pack survives that only
        // because Rust verifies it against a pinned revision first (ADR-0024);
        // no such gate exists for TDT, so it must name a directory that is
        // already on disk.
        if modelVariant == .tdtV3 && modelDirectory == nil {
            throw WorkerError.invalidArgument(
                "--model-variant tdt-v3 requires --model-dir; it has no integrity-gated download"
            )
        }
        return Self(
            modelDirectory: modelDirectory,
            modelRoot: modelRoot,
            modelVariant: modelVariant,
            tdtChunkConcurrency: tdtChunkConcurrency,
            tdtDecodeComputeUnits: tdtDecodeComputeUnits,
            shortComputeUnits: shortComputeUnits,
            longComputeUnits: longComputeUnits,
            longRegimeSeconds: longRegimeSeconds,
            emitStageTimings: emitStageTimings,
            nativeRnnt: nativeRnnt,
            encoderBuckets: encoderBuckets
        )
    }

    private static func parseEncoderBuckets(_ value: String) throws -> [Int]? {
        switch value {
        case "auto": return nil
        case "none": return []
        default:
            let seconds = try value.split(separator: ",").map { field -> Int in
                guard let parsed = Int(field), (1..<15).contains(parsed) else {
                    throw WorkerError.invalidArgument(
                        "--encoder-buckets entries must be whole seconds between 1 and 14"
                    )
                }
                return parsed
            }
            return Array(Set(seconds)).sorted()
        }
    }

    private static func parseComputeUnits(_ value: String) throws -> MLComputeUnits {
        switch value {
        case "all": .all
        case "cpu-and-gpu": .cpuAndGPU
        case "cpu-and-neural-engine": .cpuAndNeuralEngine
        case "cpu-only": .cpuOnly
        default:
            throw WorkerError.invalidArgument(
                "compute units must be all, cpu-and-gpu, cpu-and-neural-engine, or cpu-only"
            )
        }
    }
}

/// One RNNT emission on the request's own timeline. `text` is the detokenized
/// piece with the SentencePiece word-start marker already rendered as a leading
/// space, so the Rust side can group tokens into words without a vocabulary.
/// Rust's Hold-mode window merge aligns neighbouring windows on these.
private struct TokenSpan: Encodable {
    let text: String
    let startS: Double
    let endS: Double
}

private struct WorkerResponse: Encodable {
    let kind: String
    let ok: Bool
    let text: String?
    let error: String?
    let loadSeconds: Double?
    let decodeSeconds: Double?
    let resampleSeconds: Double?
    let stages: StageProfiler.Report?
    /// Vocabulary terms the model's token inventory could represent.
    let vocabularyAccepted: Int?
    /// Terms it could not, so the app can tell the user which of their words
    /// are doing nothing rather than dropping them silently.
    let vocabularyRejected: [String]?
    /// Each accepted term and the pieces it was split into. A term can
    /// tokenize successfully and still bias a path the model never emits, and
    /// nothing detects that; echoing the segmentation is what makes it
    /// inspectable.
    let vocabularyEncoded: [EncodedTerm]?
    let tokenSpans: [TokenSpan]?

    static func ready(loadSeconds: Double) -> Self {
        Self(
            kind: "ready",
            ok: true,
            text: nil,
            error: nil,
            loadSeconds: loadSeconds,
            decodeSeconds: nil,
            resampleSeconds: nil,
            stages: nil,
            vocabularyAccepted: nil,
            vocabularyRejected: nil,
            vocabularyEncoded: nil,
            tokenSpans: nil
        )
    }

    /// Upper bounds on echoed diagnostic vocabulary entries so large custom
    /// vocabularies (including 256 multi-kilobyte terms within the 1 MiB
    /// request cap) never blow past `maximumResponseBytes` while still
    /// reporting the exact `vocabularyAccepted` count.
    static let maximumDiagnosticTerms = 256
    static let maximumDiagnosticBytes = 256 * 1024

    static func vocabulary(_ report: ContextBiasStore.Report) -> Self {
        var remainingBytes = maximumDiagnosticBytes
        var boundedRejected: [String] = []
        for term in report.rejected.prefix(maximumDiagnosticTerms) {
            let cost = term.utf8.count + 4
            guard cost <= remainingBytes else { break }
            remainingBytes -= cost
            boundedRejected.append(term)
        }
        var boundedEncoded: [EncodedTerm] = []
        for entry in report.encoded.prefix(maximumDiagnosticTerms) {
            let piecesCost = entry.pieces.reduce(0) { $0 + $1.utf8.count + 4 }
            let cost = entry.term.utf8.count + piecesCost + 32
            guard cost <= remainingBytes else { break }
            remainingBytes -= cost
            boundedEncoded.append(EncodedTerm(term: entry.term, pieces: entry.pieces))
        }
        return Self(
            kind: "vocabulary",
            ok: true,
            text: nil,
            error: nil,
            loadSeconds: nil,
            decodeSeconds: nil,
            resampleSeconds: nil,
            stages: nil,
            vocabularyAccepted: report.accepted,
            vocabularyRejected: boundedRejected,
            vocabularyEncoded: boundedEncoded,
            tokenSpans: nil
        )
    }

    static func result(
        text: String,
        decodeSeconds: Double,
        resampleSeconds: Double,
        stages: StageProfiler.Report?,
        tokenSpans: [TokenSpan]
    ) -> Self {
        Self(
            kind: "result",
            ok: true,
            text: text,
            error: nil,
            loadSeconds: nil,
            decodeSeconds: decodeSeconds,
            resampleSeconds: resampleSeconds,
            stages: stages,
            vocabularyAccepted: nil,
            vocabularyRejected: nil,
            vocabularyEncoded: nil,
            tokenSpans: tokenSpans
        )
    }

    static func failure(kind: String, error: Error) -> Self {
        Self(
            kind: kind,
            ok: false,
            text: nil,
            error: error.localizedDescription,
            loadSeconds: nil,
            decodeSeconds: nil,
            resampleSeconds: nil,
            stages: nil,
            vocabularyAccepted: nil,
            vocabularyRejected: nil,
            vocabularyEncoded: nil,
            tokenSpans: nil
        )
    }
}

/// One accepted vocabulary term as the worker tokenized it.
private struct EncodedTerm: Encodable {
    let term: String
    let pieces: [String]
}

/// The `PRKV` control frame's JSON body.
private struct VocabularyRequest: Decodable {
    let terms: [String]
    /// Per-token log-probability boost.
    let score: Float
}

private struct VadResponse: Encodable {
    let kind = "vad"
    let ok = true
    let probability: Float
}

@main
private struct ParakeetCoreMLWorker {
    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            if arguments.count == 2, arguments[0] == "--vad-model" {
                try await runVad(modelURL: URL(fileURLWithPath: arguments[1]))
                return
            }
            let options = try WorkerOptions.parse(arguments)
            try await run(options: options)
        } catch {
            try? writeResponse(WorkerResponse.failure(kind: "fatal", error: error))
            FileHandle.standardError.write(Data("parakeet-coreml-worker: \(error)\n".utf8))
            Foundation.exit(1)
        }
    }

    /// A dedicated process keeps endpoint inference independent of an ASR
    /// decode in flight. Each session starts with zero recurrent state.
    private static func runVad(modelURL: URL) async throws {
        let loadStart = ContinuousClock.now
        let vad = try CoreMlVad(modelURL: modelURL)
        try writeResponse(WorkerResponse.ready(loadSeconds: seconds(since: loadStart)))
        let input = FileHandle.standardInput
        while let header = try readExactly(requestHeaderBytes, from: input) {
            let request = try parseHeader(header)
            guard request.sampleRate == 16_000, request.sampleCount == 512 else {
                throw WorkerError.invalidArgument("VAD requires 512 samples at 16000 Hz")
            }
            guard let payload = try readExactly(512 * MemoryLayout<Float>.size, from: input) else {
                throw WorkerError.truncatedRequest
            }
            let probability = try vad.probability(decodeSamples(payload, count: 512))
            try writeResponse(VadResponse(probability: probability))
        }
    }

    private static func run(options: WorkerOptions) async throws {
        let loadStart = ContinuousClock.now
        // One store shared by every decoder the worker builds — the bucketed
        // encoders each own one — so a vocabulary set once is in force
        // everywhere, whichever manager serves the next utterance.
        let bias = ContextBiasStore()
        let modelDirectory =
            options.modelDirectory
            ?? options.modelRoot?
                .appendingPathComponent(Repo.parakeetUnified.folderName, isDirectory: true)
        let hasLocalUnifiedBundle =
            modelDirectory.map {
                FileManager.default.fileExists(
                    atPath: $0.appendingPathComponent(ModelNames.ParakeetUnified.vocab).path)
            } ?? false

        let shortManager: TranscriptionEngine
        let longManager: TranscriptionEngine?
        var buckets = EncoderBuckets.empty
        let bucketDescriptions: [String]

        if options.modelVariant == .unified, options.nativeRnnt,
            let modelDirectory, hasLocalUnifiedBundle
        {
            let nativeEngine = try await NativeUnifiedEngine.load(
                modelDirectory: modelDirectory,
                requestedBuckets: options.encoderBuckets,
                shortComputeUnits: options.shortComputeUnits,
                longComputeUnits: options.longComputeUnits,
                longRegimeSeconds: Int(options.longRegimeSeconds),
                bias: bias
            )
            shortManager = .nativeUnified(nativeEngine)
            longManager = nil
            bucketDescriptions = nativeEngine.bucketDescriptions
        } else {
            shortManager = try await loadManager(
                computeUnits: options.shortComputeUnits,
                options: options,
                bias: bias
            )
            if options.longComputeUnits == options.shortComputeUnits {
                longManager = nil
            } else {
                longManager = try await loadManager(
                    computeUnits: options.longComputeUnits,
                    options: options,
                    bias: bias
                )
            }
            // Bucket encoders are Unified-only artifacts. TDT v3's published
            // encoder takes a fixed [1, 128, 1501] mel — the same 15 s window —
            // so short windows would need their own conversion (kata fgzt).
            if options.modelVariant == .unified, let modelDirectory {
                let windows =
                    options.encoderBuckets
                    ?? EncoderBuckets.availableWindows(in: modelDirectory, precision: .int8)
                if !windows.isEmpty {
                    // Bucket encoders are short by construction, so they follow the
                    // short regime's compute units.
                    buckets = try await EncoderBuckets.load(
                        windows: windows,
                        directory: modelDirectory,
                        computeUnits: options.shortComputeUnits,
                        precision: .int8,
                        rnntDecoderFactory: rnntDecoderFactory(options, bias: bias)
                    )
                }
            }
            bucketDescriptions = buckets.descriptions
        }
        let loadSeconds = seconds(since: loadStart)
        // Only when it is not the shipping default: every dictation launch
        // writes this to the app's stderr, and "unified" says nothing.
        if options.modelVariant != .unified {
            FileHandle.standardError.write(
                Data(
                    "parakeet-coreml-worker: model variant \(options.modelVariant.rawValue)\n"
                        .utf8))
        }
        if !bucketDescriptions.isEmpty {
            let windows = bucketDescriptions.joined(separator: ", ")
            FileHandle.standardError.write(
                Data("parakeet-coreml-worker: encoder buckets \(windows)\n".utf8))
        }

        // Installed after loading so Core ML's private MLModel subclasses are
        // registered and can be wrapped; see StageProfiler.install().
        if options.emitStageTimings {
            let wrapped = StageProfiler.shared.install()
            guard !wrapped.isEmpty else {
                throw WorkerError.invalidArgument(
                    "--emit-stage-timings found no MLModel prediction selector to wrap"
                )
            }
            FileHandle.standardError.write(
                Data(
                    "parakeet-coreml-worker: stage timings via \(wrapped.joined(separator: "; "))\n"
                        .utf8)
            )
        }
        try writeResponse(WorkerResponse.ready(loadSeconds: loadSeconds))

        let input = FileHandle.standardInput
        let converter = AudioConverter()
        // Parsed on first use: a worker with no vocabulary never reads it.
        var pieces: PieceVocabulary?
        while let header = try readExactly(requestHeaderBytes, from: input) {
            if header.prefix(vocabularyMagic.count) == vocabularyMagic {
                do {
                    let report = try applyVocabulary(
                        header: header,
                        input: input,
                        options: options,
                        bias: bias,
                        modelDirectory: modelDirectory,
                        pieces: &pieces
                    )
                    for entry in report.encoded.prefix(WorkerResponse.maximumDiagnosticTerms) {
                        let pieces = entry.pieces.joined(separator: " ")
                        let line =
                            "parakeet-coreml-worker: vocabulary \(entry.term) -> \(pieces)\n"
                        FileHandle.standardError.write(Data(line.utf8))
                    }
                    if report.encoded.count > WorkerResponse.maximumDiagnosticTerms {
                        let omitted = report.encoded.count - WorkerResponse.maximumDiagnosticTerms
                        let note =
                            "parakeet-coreml-worker: vocabulary omitted \(omitted) additional diagnostic entries\n"
                        FileHandle.standardError.write(Data(note.utf8))
                    }
                    try writeResponse(WorkerResponse.vocabulary(report))
                } catch {
                    try writeResponse(WorkerResponse.failure(kind: "vocabulary", error: error))
                }
                continue
            }
            var framingDesynced = false
            do {
                framingDesynced = true
                let request = try parseHeader(header)
                let payloadBytes = request.sampleCount * MemoryLayout<Float>.size
                guard let payload = try readExactly(payloadBytes, from: input) else {
                    throw WorkerError.truncatedRequest
                }
                framingDesynced = false
                let samples = decodeSamples(payload, count: request.sampleCount)

                let resampleStart = ContinuousClock.now
                let modelSamples = try converter.resample(samples, from: Double(request.sampleRate))
                let resampleSeconds = seconds(since: resampleStart)

                let thresholdSamples = Int(options.longRegimeSeconds) * 16_000
                let isLongRegime = modelSamples.count >= thresholdSamples
                // Buckets are loaded with the short regime's compute units, so
                // they may only serve a request the regime would have run with
                // those same units.
                let regimeComputeUnits =
                    isLongRegime ? options.longComputeUnits : options.shortComputeUnits
                let bucketManager =
                    regimeComputeUnits == options.shortComputeUnits
                    ? buckets.manager(forSampleCount: modelSamples.count).map(
                        TranscriptionEngine.unified) : nil
                let manager =
                    bucketManager
                    ?? (isLongRegime ? (longManager ?? shortManager) : shortManager)
                let decodeStart = ContinuousClock.now
                let profileStart =
                    options.emitStageTimings ? StageProfiler.shared.beginUtterance() : 0
                var profileEnded = false
                defer {
                    if options.emitStageTimings && !profileEnded {
                        _ = StageProfiler.shared.endUtterance(
                            startNanoseconds: profileStart, endNanoseconds: StageProfiler.now()
                        )
                    }
                }
                // `transcribeWithTimings` runs the same decode as
                // `transcribe` and reads the emission frames the greedy RNNT
                // decoder already recorded, so the token spans cost nothing
                // beyond the frame→seconds conversion.
                let transcription = try await manager.transcribeWithTimings(modelSamples)
                let text = transcription.text
                var stages =
                    options.emitStageTimings
                    ? StageProfiler.shared.endUtterance(
                        startNanoseconds: profileStart, endNanoseconds: StageProfiler.now()
                    )
                    : nil
                profileEnded = true
                stages?.resampleMs = resampleSeconds * 1_000
                let decodeSeconds = seconds(since: decodeStart)
                try writeResponse(
                    WorkerResponse.result(
                        text: text,
                        decodeSeconds: decodeSeconds,
                        resampleSeconds: resampleSeconds,
                        stages: stages,
                        tokenSpans: transcription.tokenTimings.map {
                            TokenSpan(text: $0.token, startS: $0.startTime, endS: $0.endTime)
                        }
                    )
                )
            } catch {
                try writeResponse(WorkerResponse.failure(kind: "result", error: error))
                if framingDesynced {
                    break
                }
            }
        }
    }

    /// The native decode loop, or nil to keep FluidAudio's CoreML one.
    ///
    /// A failure to build it is thrown rather than swallowed: it means the
    /// compiled decoder or joint is not the program this reimplements, and
    /// silently falling back would hide a model swap behind a latency
    /// regression.
    private static func rnntDecoderFactory(
        _ options: WorkerOptions, bias: ContextBiasStore
    ) -> UnifiedAsrManager.UnifiedRnntDecoderFactory? {
        guard options.nativeRnnt else { return nil }
        return { directory, config in
            // The blank id is a property of the loaded model, and the biasing
            // hook needs it to know which logit is the blank.
            bias.blankIndex = config.blankIdx
            return try NativeRnntDecoder(modelDirectory: directory, config: config, bias: bias)
        }
    }

    /// Build the context graph for a `PRKV` frame.
    ///
    /// Rejected terms come back to the caller rather than being logged into a
    /// stderr the bundled app discards: a term the model's inventory cannot
    /// represent boosts nothing, and silence about it is the exact failure
    /// `crate::vocabulary`'s token validation was written to prevent.
    private static func applyVocabulary(
        header: Data,
        input: FileHandle,
        options: WorkerOptions,
        bias: ContextBiasStore,
        modelDirectory: URL?,
        pieces: inout PieceVocabulary?
    ) throws -> ContextBiasStore.Report {
        let version = readUInt32(header, at: 4)
        guard version == protocolVersion else {
            throw WorkerError.unsupportedVersion(version)
        }
        let length = Int(readUInt32(header, at: 8))
        guard length <= maximumVocabularyBytes else {
            throw WorkerError.oversizedVocabulary(length)
        }
        let payload = length == 0 ? Data() : (try readExactly(length, from: input) ?? Data())
        guard payload.count == length else { throw WorkerError.truncatedRequest }
        let request: VocabularyRequest
        do {
            request = try JSONDecoder().decode(VocabularyRequest.self, from: payload)
        } catch {
            throw WorkerError.malformedVocabulary(error.localizedDescription)
        }
        guard request.score.isFinite, request.score >= 0 else {
            throw WorkerError.malformedVocabulary("score must be finite and non-negative")
        }
        // Refused rather than ignored: the CoreML decode loop has no hook to
        // add the boost, so accepting the terms would claim biasing the worker
        // is not doing.
        guard options.nativeRnnt || request.terms.isEmpty else {
            throw WorkerError.vocabularyNeedsNativeRnnt
        }
        // The native decode loop this hooks into is a Unified-only path, so the
        // TDT variant would take the terms and ignore them.
        guard options.modelVariant == .unified || request.terms.isEmpty else {
            throw WorkerError.vocabularyNeedsUnified
        }
        guard let blankIndex = bias.blankIndex else {
            throw WorkerError.malformedVocabulary("no native decoder loaded to bias")
        }
        if pieces == nil, let modelDirectory {
            pieces = try PieceVocabulary(
                vocabularyFile: modelDirectory.appendingPathComponent(
                    ModelNames.ParakeetUnified.vocab))
        }
        guard let vocabulary = pieces else {
            throw WorkerError.malformedVocabulary("the model directory is unknown")
        }
        return bias.set(
            terms: request.terms,
            score: request.score,
            vocabulary: vocabulary,
            blankIndex: blankIndex
        )
    }

    private static func loadManager(
        computeUnits: MLComputeUnits,
        options: WorkerOptions,
        bias: ContextBiasStore
    ) async throws -> TranscriptionEngine {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        switch options.modelVariant {
        case .unified:
            let manager = UnifiedAsrManager(
                configuration: configuration,
                encoderPrecision: .int8,
                rnntDecoderFactory: rnntDecoderFactory(options, bias: bias)
            )
            if let modelDirectory = options.modelDirectory {
                try await manager.loadModels(from: modelDirectory)
            } else {
                try await manager.loadModels(to: options.modelRoot, configuration: nil)
            }
            return .unified(manager)
        case .tdtV3:
            guard let modelDirectory = options.modelDirectory else {
                throw WorkerError.invalidArgument("--model-variant tdt-v3 requires --model-dir")
            }
            // `AsrModels.load` reaches the repository through `ModelHub`, which
            // fetches anything missing from HuggingFace `main`. Offline mode
            // turns that into a typed error naming the missing files, so a
            // directory this worker was pointed at is the only thing it can
            // ever run.
            ModelHub.offlineMode = true
            // `configuration.computeUnits` is what the decoder and joint get;
            // the encoder is passed separately so pinning the decode side does
            // not take the encoder off the Neural Engine with it.
            if let decodeUnits = options.tdtDecodeComputeUnits {
                configuration.computeUnits = decodeUnits
            }
            let models = try await AsrModels.load(
                from: modelDirectory,
                configuration: configuration,
                version: .v3,
                encoderPrecision: .int8,
                encoderComputeUnits: computeUnits
            )
            let manager = AsrManager(
                config: ASRConfig(parallelChunkConcurrency: options.tdtChunkConcurrency)
            )
            try await manager.loadModels(models)
            return .tdt(
                TdtSession(manager: manager, decoderLayers: AsrModelVersion.v3.decoderLayers)
            )
        }
    }
}

private struct RequestHeader {
    let sampleRate: UInt32
    let sampleCount: Int
}

private func parseHeader(_ data: Data) throws -> RequestHeader {
    guard data.prefix(protocolMagic.count) == protocolMagic else {
        throw WorkerError.invalidMagic
    }
    let version = readUInt32(data, at: 4)
    guard version == protocolVersion else {
        throw WorkerError.unsupportedVersion(version)
    }
    let sampleRate = readUInt32(data, at: 8)
    guard (8_000...384_000).contains(sampleRate) else {
        throw WorkerError.invalidSampleRate(sampleRate)
    }
    let sampleCount = readUInt32(data, at: 12)
    let maximumSampleCount = UInt64(sampleRate) * maximumAudioSeconds
    guard sampleCount > 0, UInt64(sampleCount) <= maximumSampleCount else {
        throw WorkerError.invalidSampleCount(sampleCount)
    }
    return RequestHeader(sampleRate: sampleRate, sampleCount: Int(sampleCount))
}

private func readExactly(_ count: Int, from handle: FileHandle) throws -> Data? {
    var result = Data()
    result.reserveCapacity(count)
    while result.count < count {
        let chunk = try handle.read(upToCount: count - result.count) ?? Data()
        if chunk.isEmpty {
            if result.isEmpty { return nil }
            throw WorkerError.truncatedRequest
        }
        result.append(chunk)
    }
    return result
}

private func readUInt32(_ data: Data, at offset: Int) -> UInt32 {
    UInt32(data[offset])
        | UInt32(data[offset + 1]) << 8
        | UInt32(data[offset + 2]) << 16
        | UInt32(data[offset + 3]) << 24
}

private func decodeSamples(_ data: Data, count: Int) -> [Float] {
    var samples = [Float](repeating: 0, count: count)
    _ = samples.withUnsafeMutableBytes { destination in
        data.copyBytes(to: destination)
    }
    return samples
}

private func writeResponse<Response: Encodable>(_ response: Response) throws {
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = [.sortedKeys]
    let payload = try encoder.encode(response)
    guard payload.count <= maximumResponseBytes else {
        throw WorkerError.oversizedResponse(payload.count)
    }
    var frame = Data()
    frame.reserveCapacity(MemoryLayout<UInt32>.size + payload.count)
    appendUInt32(UInt32(payload.count), to: &frame)
    frame.append(payload)
    try FileHandle.standardOutput.write(contentsOf: frame)
}

private func appendUInt32(_ value: UInt32, to data: inout Data) {
    data.append(UInt8(truncatingIfNeeded: value))
    data.append(UInt8(truncatingIfNeeded: value >> 8))
    data.append(UInt8(truncatingIfNeeded: value >> 16))
    data.append(UInt8(truncatingIfNeeded: value >> 24))
}

private func seconds(since start: ContinuousClock.Instant) -> Double {
    let duration = start.duration(to: .now)
    return Double(duration.components.seconds)
        + Double(duration.components.attoseconds) / 1_000_000_000_000_000_000
}

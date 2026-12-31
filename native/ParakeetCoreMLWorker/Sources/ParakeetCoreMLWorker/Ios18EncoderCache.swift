import CoreML
import CryptoKit
import Foundation

/// Upgrades `ios17` `constexpr_affine_dequantize` symmetric-int8 encoder MIL
/// programs to `ios18` `constexpr_blockwise_shift_scale` inside a cached
/// overlay bundle (symlinking the original verified `weights/weight.bin`).
///
/// The shipped FluidInference and `encoder-buckets-v1` int8 encoders target
/// `ios17` `constexpr_affine_dequantize` with all-zero `zero_point` tensors,
/// which aborts Apple's MPSGraph MLIR pass (`SIGABRT`) whenever Core ML routes
/// the encoder to the GPU. Upgrading only the MIL op to `ios18`
/// `constexpr_blockwise_shift_scale` keeps every weight bit identical while
/// unlocking GPU execution (e.g. ~16.5 ms vs ~25.5 ms on Apple M5 Pro for the
/// 15 s encoder, with ~7x faster load time).
enum Ios18EncoderCache {
    private static let blobSentinel: UInt32 = 0xDEAD_BEEF
    private static let int8DataType: UInt32 = 4

    /// Matches one `ios17` symmetric/affine int8 `constexpr_affine_dequantize` op.
    private static let affineRegex = try! NSRegularExpression(
        pattern:
            #"tensor<fp16, \[([0-9, ]+)\]> ([A-Za-z0-9_]+) = constexpr_affine_dequantize\(\)\["#
            + #"axis = tensor<int32, \[\]>\((\d+)\), "#
            + #"name = tensor<string, \[\]>\("([^"]+)"\), "#
            + #"quantized_data = tensor<int8, \[([0-9, ]+)\]>\(BLOBFILE\(path = tensor<string, \[\]>\("@model_path/weights/weight\.bin"\), offset = tensor<uint64, \[\]>\((\d+)\)\)\), "#
            + #"scale = tensor<fp16, \[([0-9, ]+)\]>\(BLOBFILE\(path = tensor<string, \[\]>\("@model_path/weights/weight\.bin"\), offset = tensor<uint64, \[\]>\((\d+)\)\)\), "#
            + #"zero_point = tensor<int8, \[([0-9, ]+)\]>\(BLOBFILE\(path = tensor<string, \[\]>\("@model_path/weights/weight\.bin"\), offset = tensor<uint64, \[\]>\((\d+)\)\)\)\];"#
    )

    struct PreparationResult: Equatable {
        let bundleURL: URL
        let isSafeForGPU: Bool
    }

    /// Returns a cached `ios18` overlay bundle URL when `computeUnits` can
    /// dispatch to the GPU on macOS 15+ and `bundle` is an eligible `ios17`
    /// symmetric-int8 `.mlmodelc`; otherwise returns `bundle` untouched along
    /// with whether it is known safe to dispatch to MPSGraph/GPU.
    static func prepare(
        bundle: URL,
        computeUnits: MLComputeUnits,
        cacheRoot: URL? = nil
    ) -> PreparationResult {
        guard computeUnits == .cpuAndGPU || computeUnits == .all else {
            return PreparationResult(bundleURL: bundle, isSafeForGPU: true)
        }
        let milURL = bundle.appendingPathComponent("model.mil")
        let milText = try? String(contentsOf: milURL, encoding: .utf8)
        let hasIos17Affine =
            (milText?.contains("func main<ios17>") ?? false)
            && (milText?.contains("constexpr_affine_dequantize") ?? false)
        guard hasIos17Affine else {
            return PreparationResult(bundleURL: bundle, isSafeForGPU: true)
        }
        guard #available(macOS 15.0, *) else {
            return PreparationResult(bundleURL: bundle, isSafeForGPU: false)
        }
        if let overlay = try? prepareOverlay(bundle: bundle, cacheRoot: cacheRoot) {
            return PreparationResult(bundleURL: overlay, isSafeForGPU: true)
        }
        return PreparationResult(bundleURL: bundle, isSafeForGPU: false)
    }

    /// Rewrites `model.mil` from `ios17` `constexpr_affine_dequantize` to
    /// `ios18` `constexpr_blockwise_shift_scale`, returning `nil` if the
    /// program is not an eligible `ios17` symmetric-int8 model or if any
    /// `zero_point` tensor contains a non-zero value.
    static func rewriteMil(_ mil: String, weightBlob: Data) -> String? {
        guard mil.contains("func main<ios17>"),
            mil.contains("constexpr_affine_dequantize")
        else {
            return nil
        }

        let nsMil = mil as NSString
        let fullRange = NSRange(location: 0, length: nsMil.length)
        let matches = affineRegex.matches(in: mil, range: fullRange)
        guard !matches.isEmpty else { return nil }

        // Every occurrence of `constexpr_affine_dequantize` must be accounted
        // for; partial rewrites would leave an ios17-only op inside an ios18 func.
        let literalCount = mil.components(separatedBy: "constexpr_affine_dequantize").count - 1
        guard matches.count == literalCount else { return nil }

        // Validate every referenced zero_point blob is strictly all-zero int8.
        var verifiedZeroPointOffsets = Set<Int>()
        for match in matches {
            guard let zpOffset = Int(nsMil.substring(with: match.range(at: 10))) else {
                return nil
            }
            if !verifiedZeroPointOffsets.contains(zpOffset) {
                guard isAllZeroInt8Record(at: zpOffset, in: weightBlob) else {
                    return nil
                }
                verifiedZeroPointOffsets.insert(zpOffset)
            }
        }

        var output = String()
        output.reserveCapacity(mil.utf8.count)
        var cursor = 0
        for match in matches {
            let matchRange = match.range
            if matchRange.location > cursor {
                output.append(
                    nsMil.substring(with: NSRange(location: cursor, length: matchRange.location - cursor))
                )
            }
            let outShape = nsMil.substring(with: match.range(at: 1))
            let variable = nsMil.substring(with: match.range(at: 2))
            guard let axis = Int(nsMil.substring(with: match.range(at: 3))) else { return nil }
            let name = nsMil.substring(with: match.range(at: 4))
            let qShape = nsMil.substring(with: match.range(at: 5))
            let qOffset = nsMil.substring(with: match.range(at: 6))
            let scaleOffset = nsMil.substring(with: match.range(at: 8))

            let dims = qShape.split(separator: ",").compactMap {
                Int($0.trimmingCharacters(in: .whitespaces))
            }
            guard axis >= 0, axis < dims.count else { return nil }
            var scaleDims = [Int](repeating: 1, count: dims.count)
            scaleDims[axis] = dims[axis]
            let scaleShape = scaleDims.map(String.init).joined(separator: ", ")

            output.append(
                "tensor<fp16, [\(outShape)]> \(variable) = constexpr_blockwise_shift_scale("
                    + "data = tensor<int8, [\(qShape)]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), offset = tensor<uint64, []>(\(qOffset)))), "
                    + "scale = tensor<fp16, [\(scaleShape)]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), offset = tensor<uint64, []>(\(scaleOffset)))))"
                    + "[name = tensor<string, []>(\"\(name)\")];"
            )
            cursor = matchRange.location + matchRange.length
        }
        if cursor < nsMil.length {
            output.append(nsMil.substring(from: cursor))
        }

        if let progRange = output.range(of: "program(1.0)") {
            output.replaceSubrange(progRange, with: "program(1.3)")
        }
        guard let funcRange = output.range(of: "func main<ios17>") else { return nil }
        output.replaceSubrange(funcRange, with: "func main<ios18>")
        return output
    }

    private static func isAllZeroInt8Record(at offset: Int, in blob: Data) -> Bool {
        blob.withUnsafeBytes { raw in
            guard offset >= 0, offset + 32 <= raw.count else { return false }
            let record = raw.baseAddress! + offset
            let sentinel = record.loadUnaligned(fromByteOffset: 0, as: UInt32.self)
            let dataType = record.loadUnaligned(fromByteOffset: 4, as: UInt32.self)
            let byteCount = Int(record.loadUnaligned(fromByteOffset: 8, as: UInt64.self))
            let dataOffset = Int(record.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
            guard sentinel == blobSentinel, dataType == int8DataType,
                byteCount >= 0, dataOffset >= 0, dataOffset + byteCount <= raw.count
            else { return false }
            let bytes = (raw.baseAddress! + dataOffset).assumingMemoryBound(to: UInt8.self)
            for i in 0..<byteCount {
                if bytes[i] != 0 { return false }
            }
            return true
        }
    }

    private static func prepareOverlay(bundle: URL, cacheRoot: URL?) throws -> URL? {
        let milURL = bundle.appendingPathComponent("model.mil")
        let weightURL = bundle.appendingPathComponent("weights/weight.bin").standardizedFileURL
        let fm = FileManager.default
        guard fm.fileExists(atPath: milURL.path), fm.fileExists(atPath: weightURL.path) else {
            return nil
        }

        let milData = try Data(contentsOf: milURL)
        guard let milText = String(data: milData, encoding: .utf8),
            milText.contains("func main<ios17>"),
            milText.contains("constexpr_affine_dequantize")
        else {
            return nil
        }

        let weightSize =
            (try? fm.attributesOfItem(atPath: weightURL.path)[.size] as? NSNumber)?.uint64Value ?? 0
        var hasher = SHA256()
        hasher.update(data: milData)
        hasher.update(data: Data("\0\(weightURL.path)\0\(weightSize)".utf8))
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()

        let root =
            cacheRoot
            ?? fm.urls(for: .cachesDirectory, in: .userDomainMask).first!
            .appendingPathComponent("com.parakeet.rs/ios18-mil", isDirectory: true)
        let entryDir = root.appendingPathComponent(String(digest.prefix(24)), isDirectory: true)
        let overlayURL = entryDir.appendingPathComponent(bundle.lastPathComponent, isDirectory: true)
        let cachedMil = overlayURL.appendingPathComponent("model.mil")
        let cachedWeight = overlayURL.appendingPathComponent("weights/weight.bin")

        if fm.fileExists(atPath: cachedMil.path),
            (try? fm.destinationOfSymbolicLink(atPath: cachedWeight.path)) == weightURL.path
        {
            return overlayURL
        }

        let weightBlob = try Data(contentsOf: weightURL, options: .mappedIfSafe)
        guard let rewritten = rewriteMil(milText, weightBlob: weightBlob) else {
            return nil
        }

        try fm.createDirectory(at: entryDir, withIntermediateDirectories: true)
        let stagingURL = entryDir.appendingPathComponent(
            ".staging-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: stagingURL) }
        try fm.createDirectory(
            at: stagingURL.appendingPathComponent("weights", isDirectory: true),
            withIntermediateDirectories: true
        )
        try fm.createSymbolicLink(
            atPath: stagingURL.appendingPathComponent("weights/weight.bin").path,
            withDestinationPath: weightURL.path
        )
        for name in ["coremldata.bin", "metadata.json"] {
            let src = bundle.appendingPathComponent(name)
            if fm.fileExists(atPath: src.path) {
                try fm.copyItem(at: src, to: stagingURL.appendingPathComponent(name))
            }
        }
        let analyticsSrc = bundle.appendingPathComponent("analytics", isDirectory: true)
        if fm.fileExists(atPath: analyticsSrc.path) {
            try fm.copyItem(
                at: analyticsSrc,
                to: stagingURL.appendingPathComponent("analytics", isDirectory: true)
            )
        }
        try Data(rewritten.utf8).write(to: stagingURL.appendingPathComponent("model.mil"))

        if fm.fileExists(atPath: overlayURL.path) {
            if (try? fm.destinationOfSymbolicLink(atPath: cachedWeight.path)) == weightURL.path,
                fm.fileExists(atPath: cachedMil.path)
            {
                return overlayURL
            }
            try? fm.removeItem(at: overlayURL)
        }
        do {
            try fm.moveItem(at: stagingURL, to: overlayURL)
        } catch {
            // Another worker process won the race to populate the same digest.
            guard fm.fileExists(atPath: cachedMil.path) else { throw error }
        }
        return overlayURL
    }
}

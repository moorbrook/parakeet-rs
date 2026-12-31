import Accelerate
import Foundation
import ParakeetRnntKernels

/// The weights of a compiled ML Program, read straight out of its bundle.
///
/// A `.mlmodelc` directory carries its constants in `weights/weight.bin` and
/// names them in `model.mil`, which is plain text. Reading them here is what
/// lets the RNNT decode loop run natively instead of through a Core ML
/// dispatch per step: the same numbers, without the driver round trip.
///
/// Nothing about this is a general MIL reader. It resolves named fp16
/// constants and validates every one against the blob record that precedes it,
/// so a model whose export renames or reshapes a tensor fails here rather than
/// loading the wrong matrix.
struct MilWeightBlob {
    /// A blob record: 32 bytes of metadata, 64-byte aligned, ahead of the data.
    private static let sentinel: UInt32 = 0xDEAD_BEEF
    private static let fp16DataType: UInt32 = 1

    private let blob: Data
    private let constants: [String: (shape: [Int], offset: Int)]

    init(bundle: URL) throws {
        blob = try Data(
            contentsOf: bundle.appendingPathComponent("weights/weight.bin"),
            options: .mappedIfSafe
        )
        let program = try String(
            contentsOf: bundle.appendingPathComponent("model.mil"), encoding: .utf8)
        constants = try Self.parse(program)
    }

    /// `tensor<fp16, [1025, 640]> NAME = const()[... offset = tensor<uint64, []>(64)]`
    private static func parse(_ program: String) throws -> [String: (shape: [Int], offset: Int)] {
        let expression = try NSRegularExpression(
            pattern:
                #"tensor<fp16, \[([0-9, ]+)\]> ([A-Za-z0-9_]+) = const\(\)[^;]*?"#
                + #"offset = tensor<uint64, \[\]>\((\d+)\)"#
        )
        var found: [String: (shape: [Int], offset: Int)] = [:]
        let range = NSRange(program.startIndex..<program.endIndex, in: program)
        for match in expression.matches(in: program, range: range) {
            guard let shapeRange = Range(match.range(at: 1), in: program),
                let nameRange = Range(match.range(at: 2), in: program),
                let offsetRange = Range(match.range(at: 3), in: program),
                let offset = Int(program[offsetRange])
            else { continue }
            let shape = program[shapeRange]
                .split(separator: ",")
                .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            found[String(program[nameRange])] = (shape, offset)
        }
        return found
    }

    enum LoadError: LocalizedError {
        case missingConstant(String)
        case shapeMismatch(String, [Int], [Int])
        case corruptRecord(String)

        var errorDescription: String? {
            switch self {
            case .missingConstant(let name):
                "compiled model has no fp16 constant named \(name)"
            case .shapeMismatch(let name, let found, let wanted):
                "\(name) has shape \(found), expected \(wanted)"
            case .corruptRecord(let name):
                "\(name) does not point at an fp16 blob record of the declared size"
            }
        }
    }

    /// The declared shape of a named fp16 constant.
    func shape(_ name: String) throws -> [Int] {
        guard let entry = constants[name] else { throw LoadError.missingConstant(name) }
        return entry.shape
    }

    /// The named constant as fp16 values, checked against `shape`.
    func fp16(_ name: String, shape wanted: [Int]) throws -> [Float16] {
        guard let entry = constants[name] else { throw LoadError.missingConstant(name) }
        guard entry.shape == wanted else {
            throw LoadError.shapeMismatch(name, entry.shape, wanted)
        }
        let count = wanted.reduce(1, *)
        return try blob.withUnsafeBytes { raw -> [Float16] in
            guard entry.offset >= 0, entry.offset + 32 <= raw.count else {
                throw LoadError.corruptRecord(name)
            }
            let record = raw.baseAddress! + entry.offset
            let sentinel = record.loadUnaligned(fromByteOffset: 0, as: UInt32.self)
            let dataType = record.loadUnaligned(fromByteOffset: 4, as: UInt32.self)
            let byteCount = Int(record.loadUnaligned(fromByteOffset: 8, as: UInt64.self))
            let dataOffset = Int(record.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
            guard sentinel == Self.sentinel, dataType == Self.fp16DataType,
                byteCount == count * MemoryLayout<Float16>.size,
                dataOffset >= 0, dataOffset + byteCount <= raw.count
            else { throw LoadError.corruptRecord(name) }
            return [Float16](
                unsafeUninitializedCapacity: count,
                initializingWith: { buffer, initialized in
                    memcpy(buffer.baseAddress!, raw.baseAddress! + dataOffset, byteCount)
                    initialized = count
                })
        }
    }

    /// The named constant widened to fp32, for the projections that go through
    /// BLAS (`projectEncoder`, layer-0 `W_ih · embed` precomputation).
    func fp32(_ name: String, shape: [Int]) throws -> [Float] {
        try fp16(name, shape: shape).map(Float.init)
    }
}

/// A row-major per-segment symmetric int8 matrix read directly by the NEON
/// `sdot` kernel.
///
/// Quantizing the active LSTM and joint weights at load time halves memory
/// traffic and shrinks the active decode working set to ~5.7 MiB, keeping it
/// resident inside Apple Silicon's L2 cache while reproducing every captured
/// Core ML step and every gold-corpus transcript byte-for-byte.
final class QuantizedRowMatrix {
    let rows: Int
    let columns: Int
    let segmentColumns: Int

    private let q8Storage: UnsafeMutablePointer<Int8>
    private let q8Scales: UnsafeMutablePointer<Float>

    init(rows: Int, columns: Int, values: [Float16], segmentColumns: Int? = nil) {
        precondition(values.count == rows * columns)
        let segCols = segmentColumns ?? columns
        precondition(segCols > 0 && columns % segCols == 0)
        self.rows = rows
        self.columns = columns
        self.segmentColumns = segCols

        let q8 = UnsafeMutableRawPointer.allocate(
            byteCount: max(values.count, 1),
            alignment: 128
        ).bindMemory(to: Int8.self, capacity: max(values.count, 1))
        let scaleCount = rows * (columns / segCols)
        let scales = UnsafeMutableRawPointer.allocate(
            byteCount: max(scaleCount, 1) * MemoryLayout<Float>.size,
            alignment: 64
        ).bindMemory(to: Float.self, capacity: max(scaleCount, 1))
        values.withUnsafeBytes { raw in
            let fp16Ptr = raw.bindMemory(to: UInt16.self).baseAddress!
            parakeet_rnnt_quantize_matrix_q8(fp16Ptr, q8, scales, rows, columns, segCols)
        }
        self.q8Storage = q8
        self.q8Scales = scales
    }

    /// Two matrices with the same row count, interleaved row by row (`[W_ih | W_hh]`),
    /// each half quantized with its own per-row scale.
    convenience init(interleavingRowsOf first: [Float16], _ second: [Float16], rows: Int) {
        precondition(rows > 0)
        let columns = first.count / rows
        precondition(first.count == rows * columns && second.count == rows * columns)
        var packed = [Float16](repeating: 0, count: 2 * rows * columns)
        for row in 0..<rows {
            let destination = row * 2 * columns
            let source = row * columns
            packed.replaceSubrange(
                destination..<(destination + columns),
                with: first[source..<(source + columns)])
            packed.replaceSubrange(
                (destination + columns)..<(destination + 2 * columns),
                with: second[source..<(source + columns)])
        }
        self.init(rows: rows, columns: 2 * columns, values: packed, segmentColumns: columns)
    }

    deinit {
        q8Storage.deallocate()
        q8Scales.deallocate()
    }

    var rawQ8: UnsafePointer<Int8> { UnsafePointer(q8Storage) }
    var rawScales: UnsafePointer<Float> { UnsafePointer(q8Scales) }

    func multiply(
        vector: UnsafePointer<Float>,
        bias: UnsafePointer<Float>,
        into out: UnsafeMutablePointer<Float>,
        chunks: Int
    ) {
        parakeet_rnnt_matvec_q8_parallel(
            q8Storage, q8Scales, vector, bias, out, rows, columns, segmentColumns, max(chunks, 1))
    }
}

/// Round a buffer to fp16 and back, which is what a cast to an fp16 tensor does.
func roundToFloat16(_ values: UnsafeMutablePointer<Float>, count: Int) {
    parakeet_rnnt_round_fp16(values, count)
}

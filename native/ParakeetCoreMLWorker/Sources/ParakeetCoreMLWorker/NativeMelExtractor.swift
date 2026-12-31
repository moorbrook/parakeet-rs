import Accelerate
import CoreML
import Foundation

/// Accelerate-backed log-mel front end matching NeMo's
/// `AudioToMelSpectrogramPreprocessor` for `nvidia/parakeet-unified-en-0.6b`:
/// `n_fft=512`, `win_length=400`, `hop_length=160`, `n_mels=128`, symmetric
/// Hann window, `preemph=0.97`, center zero-padding, Slaney mel filterbank,
/// `log(x + 2^-24)`, and unbiased `per_feature` normalization over valid frames.
///
/// Compared to FluidAudio's per-frame complex DFT + scalar normalization +
/// transpose, this runs real-to-complex `vDSP_fft_zrip` only over
/// `0..<validFrames`, projects all frames in one `cblas_sgemm` directly into
/// the `[1, 128, totalFrames]` output buffer, and normalizes contiguous rows
/// with vDSP/vForce.
final class NativeMelExtractor {
    static let sampleRate = 16_000
    static let nMels = 128
    static let nFFT = 512
    static let halfFFT = nFFT / 2
    static let numFreqBins = halfFFT + 1
    static let hopLength = 160
    static let winLength = 400
    static let padLength = nFFT / 2
    static let windowOffset = (nFFT - winLength) / 2
    static let preemph: Float = 0.97
    static let logFloor: Float = powf(2, -24)
    static let stdFloor: Float = 1e-5

    private let fftSetup: FFTSetup
    private let log2n: vDSP_Length
    private let hannWindow: [Float]
    /// `[nMels, numFreqBins]` row-major Slaney filterbank pre-scaled by `0.25`
    /// to cancel `vDSP_fft_zrip`'s 2x forward amplitude factor (`2^2 = 4`).
    private let scaledFilterbank: [Float]

    // Reusable per-call scratch buffers (resized lazily, never shrunk).
    private var paddedAudio: [Float] = []
    private var frameBuffer: [Float]
    private var splitReal: [Float]
    private var splitImag: [Float]
    private var powerMatrix: [Float] = []

    init() {
        self.log2n = vDSP_Length(9)  // log2(512)
        guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
            fatalError("vDSP_create_fftsetup(9) failed")
        }
        self.fftSetup = setup
        self.hannWindow = Self.makeHannWindow(length: Self.winLength)
        self.scaledFilterbank = Self.makeScaledSlaneyFilterbank(
            nFFT: Self.nFFT,
            nMels: Self.nMels,
            sampleRate: Self.sampleRate,
            scale: 0.25
        )
        self.frameBuffer = [Float](repeating: 0, count: Self.nFFT)
        self.splitReal = [Float](repeating: 0, count: Self.halfFFT)
        self.splitImag = [Float](repeating: 0, count: Self.halfFFT)
    }

    deinit {
        vDSP_destroy_fftsetup(fftSetup)
    }

    /// Compute `(mel, melLength)` for one encoder window of `windowSamples`
    /// samples whose prefix `samples[0..<validCount]` is real audio.
    func features(
        samples: UnsafePointer<Float>,
        validCount: Int,
        windowSamples: Int
    ) throws -> (mel: MLMultiArray, length: MLMultiArray) {
        let totalFrames = windowSamples / Self.hopLength + 1
        let clampedValid = max(0, min(validCount, windowSamples))
        let validFrames = min(clampedValid / Self.hopLength, totalFrames)

        let melArray = try MLMultiArray(
            shape: [1, NSNumber(value: Self.nMels), NSNumber(value: totalFrames)],
            dataType: .float32
        )
        let lengthArray = try MLMultiArray(shape: [1], dataType: .int32)
        lengthArray[0] = NSNumber(value: validFrames)

        guard validFrames > 0, clampedValid > 0 else {
            melArray.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, _ in
                _ = memset(ptr.baseAddress!, 0, Self.nMels * totalFrames * MemoryLayout<Float>.size)
            }
            return (melArray, lengthArray)
        }

        // Only populate `paddedAudio` up to the last sample read by frame `validFrames - 1`.
        let lastReadIndex = (validFrames - 1) * Self.hopLength + Self.windowOffset + Self.winLength
        let neededPadded = max(lastReadIndex, Self.padLength + clampedValid + 1)
        if paddedAudio.count < neededPadded {
            paddedAudio = [Float](repeating: 0, count: neededPadded)
        }

        paddedAudio.withUnsafeMutableBufferPointer { padPtr in
            let padBase = padPtr.baseAddress!
            // Zero left center-padding and trailing region after preemphasized samples.
            _ = memset(padBase, 0, Self.padLength * MemoryLayout<Float>.size)
            let tailStart = Self.padLength + clampedValid
            if tailStart < neededPadded {
                _ = memset(
                    padBase + tailStart,
                    0,
                    (neededPadded - tailStart) * MemoryLayout<Float>.size
                )
            }

            // Preemphasis: y[0] = x[0], y[n] = x[n] - 0.97 * x[n-1].
            padBase[Self.padLength] = samples[0]
            if clampedValid > 1 {
                var negPreemph = -Self.preemph
                vDSP_vsma(
                    samples, 1,
                    &negPreemph,
                    samples + 1, 1,
                    padBase + Self.padLength + 1, 1,
                    vDSP_Length(clampedValid - 1)
                )
            }
            // Match NeMo over a zero-padded window buffer: the first padded zero
            // sample sees `-preemph * x[clampedValid - 1]`.
            if clampedValid < windowSamples {
                padBase[Self.padLength + clampedValid] = -Self.preemph * samples[clampedValid - 1]
            }
        }

        let powerNeeded = validFrames * Self.numFreqBins
        if powerMatrix.count < powerNeeded {
            powerMatrix = [Float](repeating: 0, count: powerNeeded)
        }

        // Windowed real-to-complex FFTs for valid frames only -> powerMatrix [validFrames, 257].
        paddedAudio.withUnsafeBufferPointer { padPtr in
            hannWindow.withUnsafeBufferPointer { winPtr in
                frameBuffer.withUnsafeMutableBufferPointer { framePtr in
                    splitReal.withUnsafeMutableBufferPointer { realPtr in
                        splitImag.withUnsafeMutableBufferPointer { imagPtr in
                            powerMatrix.withUnsafeMutableBufferPointer { powerPtr in
                                let padBase = padPtr.baseAddress!
                                let winBase = winPtr.baseAddress!
                                let frameBase = framePtr.baseAddress!
                                let realBase = realPtr.baseAddress!
                                let imagBase = imagPtr.baseAddress!
                                let powerBase = powerPtr.baseAddress!
                                // Left and right zero margins inside the 512-sample FFT buffer
                                // never change across frames.
                                _ = memset(
                                    frameBase, 0, Self.windowOffset * MemoryLayout<Float>.size)
                                let rightOffset = Self.windowOffset + Self.winLength
                                _ = memset(
                                    frameBase + rightOffset,
                                    0,
                                    (Self.nFFT - rightOffset) * MemoryLayout<Float>.size
                                )
                                var split = DSPSplitComplex(realp: realBase, imagp: imagBase)

                                for frameIdx in 0..<validFrames {
                                    let audioStart = frameIdx * Self.hopLength + Self.windowOffset
                                    vDSP_vmul(
                                        padBase + audioStart, 1,
                                        winBase, 1,
                                        frameBase + Self.windowOffset, 1,
                                        vDSP_Length(Self.winLength)
                                    )
                                    frameBase.withMemoryRebound(
                                        to: DSPComplex.self, capacity: Self.halfFFT
                                    ) { complexPtr in
                                        vDSP_ctoz(complexPtr, 2, &split, 1, vDSP_Length(Self.halfFFT))
                                    }
                                    vDSP_fft_zrip(
                                        fftSetup,
                                        &split,
                                        1,
                                        log2n,
                                        FFTDirection(kFFTDirection_Forward)
                                    )
                                    let rowOut = powerBase + frameIdx * Self.numFreqBins
                                    let dc = realBase[0]
                                    let nyquist = imagBase[0]
                                    rowOut[0] = dc * dc
                                    var interior = DSPSplitComplex(
                                        realp: realBase + 1, imagp: imagBase + 1)
                                    vDSP_zvmags(
                                        &interior, 1, rowOut + 1, 1, vDSP_Length(Self.halfFFT - 1))
                                    rowOut[Self.halfFFT] = nyquist * nyquist
                                }
                            }
                        }
                    }
                }
            }
        }

        // Batched filterbank projection directly into [1, nMels, totalFrames]
        // followed by vectorized log and unbiased per-feature normalization.
        melArray.withUnsafeMutableBufferPointer(ofType: Float.self) { melBuf, _ in
            let dstBase = melBuf.baseAddress!
            scaledFilterbank.withUnsafeBufferPointer { filterPtr in
                powerMatrix.withUnsafeBufferPointer { powerPtr in
                    cblas_sgemm(
                        CblasRowMajor,
                        CblasNoTrans,
                        CblasTrans,
                        Int32(Self.nMels),
                        Int32(validFrames),
                        Int32(Self.numFreqBins),
                        1.0,
                        filterPtr.baseAddress!,
                        Int32(Self.numFreqBins),
                        powerPtr.baseAddress!,
                        Int32(Self.numFreqBins),
                        0.0,
                        dstBase,
                        Int32(totalFrames)
                    )
                }
            }

            var logGuard = Self.logFloor
            var vCount = Int32(validFrames)
            let denom = Float(validFrames > 1 ? validFrames - 1 : 1)
            let padTailCount = totalFrames - validFrames
            let padTailBytes = padTailCount * MemoryLayout<Float>.size

            for m in 0..<Self.nMels {
                let row = dstBase + m * totalFrames
                vDSP_vsadd(row, 1, &logGuard, row, 1, vDSP_Length(validFrames))
                vvlogf(row, row, &vCount)

                var mean: Float = 0
                vDSP_meanv(row, 1, &mean, vDSP_Length(validFrames))
                var negMean = -mean
                vDSP_vsadd(row, 1, &negMean, row, 1, vDSP_Length(validFrames))

                var sumSq: Float = 0
                vDSP_svesq(row, 1, &sumSq, vDSP_Length(validFrames))
                var invStd = 1.0 / ((sumSq / denom).squareRoot() + Self.stdFloor)
                vDSP_vsmul(row, 1, &invStd, row, 1, vDSP_Length(validFrames))

                if padTailCount > 0 {
                    _ = memset(row + validFrames, 0, padTailBytes)
                }
            }
        }

        return (melArray, lengthArray)
    }

    private static func makeHannWindow(length: Int) -> [Float] {
        var window = [Float](repeating: 0, count: length)
        let divisor = Float(length - 1)
        for i in 0..<length {
            window[i] = 0.5 * (1.0 - cos(2.0 * Float.pi * Float(i) / divisor))
        }
        return window
    }

    private static func makeScaledSlaneyFilterbank(
        nFFT: Int,
        nMels: Int,
        sampleRate: Int,
        scale: Float
    ) -> [Float] {
        let numFreqBins = nFFT / 2 + 1
        let fMin: Float = 0.0
        let fMax: Float = Float(sampleRate) / 2.0
        let fSp: Float = 200.0 / 3.0
        let minLogHz: Float = 1000.0
        let minLogMel: Float = minLogHz / fSp
        let logStep: Float = log(6.4) / 27.0

        func hzToMel(_ hz: Float) -> Float {
            hz >= minLogHz ? minLogMel + log(hz / minLogHz) / logStep : hz / fSp
        }
        func melToHz(_ mel: Float) -> Float {
            mel >= minLogMel ? minLogHz * exp(logStep * (mel - minLogMel)) : fSp * mel
        }

        let melMin = hzToMel(fMin)
        let melMax = hzToMel(fMax)
        var melPoints = [Float](repeating: 0, count: nMels + 2)
        for i in 0..<(nMels + 2) {
            let mel = melMin + Float(i) * (melMax - melMin) / Float(nMels + 1)
            melPoints[i] = melToHz(mel)
        }

        var fftFreqs = [Float](repeating: 0, count: numFreqBins)
        for i in 0..<numFreqBins {
            fftFreqs[i] = Float(i) * Float(sampleRate) / Float(nFFT)
        }

        var flat = [Float](repeating: 0, count: nMels * numFreqBins)
        for m in 0..<nMels {
            let fLeft = melPoints[m]
            let fCenter = melPoints[m + 1]
            let fRight = melPoints[m + 2]
            let norm = scale * (2.0 / (fRight - fLeft))
            let rowStart = m * numFreqBins
            for f in 0..<numFreqBins {
                let freq = fftFreqs[f]
                if freq >= fLeft && freq < fCenter {
                    flat[rowStart + f] = norm * (freq - fLeft) / (fCenter - fLeft)
                } else if freq >= fCenter && freq <= fRight {
                    flat[rowStart + f] = norm * (fRight - freq) / (fRight - fCenter)
                }
            }
        }
        return flat
    }
}

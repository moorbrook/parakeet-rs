import Testing

@testable import ParakeetCoreMLWorker

@Suite("Encoder bucket routing")
struct EncoderBucketsTests {
    private let windows = [2, 5, 8]

    @Test("an utterance goes to the narrowest window that holds it")
    func picksTheNarrowestFittingWindow() {
        #expect(EncoderBuckets.select(from: windows, sampleCount: 1) == 2)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 16_000) == 2)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 48_000) == 5)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 100_000) == 8)
    }

    @Test("a window holds up to its frame-rounded capacity and spills past it")
    func boundaryUsesFrameRoundedCapacity() {
        // 2 s = 32,000 (25 * 1280) and 8 s = 128,000 (100 * 1280) divide evenly.
        #expect(EncoderBuckets.select(from: windows, sampleCount: 32_000) == 2)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 32_001) == 5)
        // 5 s = 80,000 rounds down to 62 * 1280 = 79,360 samples per pass;
        // 79,361..80,000 must route to 8 s instead of running two 5 s passes.
        #expect(EncoderBuckets.select(from: windows, sampleCount: 79_360) == 5)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 79_361) == 8)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 80_000) == 8)
        #expect(EncoderBuckets.select(from: [5], sampleCount: 79_360) == 5)
        #expect(EncoderBuckets.select(from: [5], sampleCount: 79_361) == nil)
        #expect(EncoderBuckets.select(from: windows, sampleCount: 128_000) == 8)
    }

    @Test("an utterance longer than every window falls through to the caller")
    func tooLongFallsThrough() {
        #expect(EncoderBuckets.select(from: windows, sampleCount: 128_001) == nil)
    }

    @Test("routing does not depend on the order windows were given in")
    func unsortedWindowsRouteTheSame() {
        #expect(EncoderBuckets.select(from: [8, 2, 5], sampleCount: 48_000) == 5)
    }

    @Test("with no buckets every utterance falls through")
    func noBucketsFallThrough() {
        #expect(EncoderBuckets.select(from: [], sampleCount: 1) == nil)
    }
}

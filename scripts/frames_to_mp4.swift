// frames_to_mp4.swift - encode f00000.png, f00001.png, ... into an H.264 MP4 with AVFoundation.
//   swift scripts/frames_to_mp4.swift <frame dir> <fps> <out.mp4> [width height bitrate]
// With width, height and bitrate, the frames are scaled down (for a small copy, e.g. GitHub's 10 MB limit).
// Used by scripts/tpu_video.py so the video needs no ffmpeg.
import AVFoundation
import AppKit

let args = CommandLine.arguments
guard args.count == 4 || args.count == 7, let fps = Int32(args[2]) else {
    FileHandle.standardError.write("usage: frames_to_mp4.swift <dir> <fps> <out.mp4> [width height bitrate]\n".data(using: .utf8)!)
    exit(2)
}
let dir = URL(fileURLWithPath: args[1])
let out = URL(fileURLWithPath: args[3])
let frames = try FileManager.default.contentsOfDirectory(atPath: dir.path)
    .filter { $0.hasPrefix("f") && $0.hasSuffix(".png") }.sorted()
guard let first = NSImage(contentsOf: dir.appendingPathComponent(frames[0])),
      let firstCG = first.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
let w = args.count == 7 ? Int(args[4])! : firstCG.width
let h = args.count == 7 ? Int(args[5])! : firstCG.height
let bitrate = args.count == 7 ? Int(args[6])! : 6_000_000
try? FileManager.default.removeItem(at: out)
let writer = try AVAssetWriter(outputURL: out, fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
    AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: bitrate]])
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
    kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)
for (i, name) in frames.enumerated() {
    autoreleasepool {
        guard let img = NSImage(contentsOf: dir.appendingPathComponent(name)),
              let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return }
        while !input.isReadyForMoreMediaData { usleep(1000) }
        var pb: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
        guard let buf = pb else { return }
        CVPixelBufferLockBaseAddress(buf, [])
        let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buf), width: w, height: h, bitsPerComponent: 8,
                            bytesPerRow: CVPixelBufferGetBytesPerRow(buf), space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)!
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        CVPixelBufferUnlockBaseAddress(buf, [])
        adaptor.append(buf, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: fps))
    }
}
input.markAsFinished()
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()
if writer.status != .completed { print("failed:", writer.error ?? "?"); exit(1) }
print("frames_to_mp4: \(frames.count) frames -> \(out.path)")

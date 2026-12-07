// Launch the production metallib directly, before the Day 4 Task 2 dispatcher exists.
import Foundation
import Metal

let args = CommandLine.arguments
let (m, n, k) = (Int(args[2])!, Int(args[3])!, Int(args[4])!)
let gpu = MTLCreateSystemDefaultDevice()!
let library = try gpu.makeLibrary(URL: URL(fileURLWithPath: args[1]))
let name = "quantized_matmul_simdgroup_w4a16_g128_bf16"
let pipeline = try gpu.makeComputePipelineState(function: library.makeFunction(name: name)!)
precondition(pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 128)

let queue = gpu.makeCommandQueue()!
let command = queue.makeCommandBuffer()!
let encoder = command.makeComputeCommandEncoder()!
encoder.setComputePipelineState(pipeline)
let bytes = FileHandle.standardInput.readDataToEndOfFile()
let sizes = [2*k*(n/128), 2*k*(n/128), 2*m*n, 4*k*(n/8)]
precondition(bytes.count == sizes.reduce(0, +))
bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
    var start = 0
    for (index, size) in sizes.enumerated() {
        let input = gpu.makeBuffer(bytes: raw.baseAddress!.advanced(by: start),
                                   length: size, options: .storageModeShared)!
        encoder.setBuffer(input, offset: 0, index: index)
        start += size
    }
}
let prefix = 256
let suffix = 2 * (32 * k + 32)
let out = gpu.makeBuffer(length: prefix + 2*m*k + suffix, options: .storageModeShared)!
memset(out.contents(), 0xa5, out.length)
encoder.setBuffer(out, offset: prefix, index: 4)
for (i, dim) in [m, n, k].enumerated() {
    var value = Int32(dim)
    encoder.setBytes(&value, length: 4, index: 5 + i)
}
encoder.dispatchThreadgroups(MTLSize(width: (k+31)/32, height: (m+31)/32, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
encoder.endEncoding()
command.commit()
command.waitUntilCompleted()
precondition(command.status == .completed, String(describing: command.error))
FileHandle.standardOutput.write(Data(bytes: out.contents(), count: out.length))

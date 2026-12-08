// Hand-written stand-in for the parts of Apple's Metal API that Qwen4Metal
// uses, so the Swift host code can be TYPE-CHECKED on Linux
// (tools/typecheck_metal.sh). Signatures follow Apple's documentation; this is
// not the SDK, and passing this check does not mean the code compiles with Xcode.
@_exported import Foundation

public enum MTLGPUFamily: Int { case apple7 = 1007, apple8 = 1008, apple9 = 1009, apple10 = 1010 }
public struct MTLResourceOptions: OptionSet {
    public let rawValue: UInt
    public init(rawValue: UInt) { self.rawValue = rawValue }
    public static let storageModeShared = MTLResourceOptions([])
    public static let cpuCacheModeWriteCombined = MTLResourceOptions(rawValue: 1)
}
public struct MTLSize { public var width, height, depth: Int
    public init(width: Int, height: Int, depth: Int) { self.width = width; self.height = height; self.depth = depth } }
public protocol MTLAllocation: AnyObject {}
public protocol MTLResource: MTLAllocation { var label: String? { get set } }
public protocol MTLBuffer: MTLResource { func contents() -> UnsafeMutableRawPointer; var length: Int { get } }
public protocol MTLFunction: AnyObject {}
public protocol MTLComputePipelineState: AnyObject {}
public class MTLCompileOptions {}
public protocol MTLLibrary: AnyObject { func makeFunction(name: String) -> MTLFunction? }
public class MTLResidencySetDescriptor { public init() {}; public var label: String?; public var initialCapacity: Int = 0 }
public protocol MTLResidencySet: AnyObject {
    func addAllocation(_ a: MTLAllocation); func removeAllocation(_ a: MTLAllocation); func commit() }
public protocol MTLComputeCommandEncoder: AnyObject {
    func setComputePipelineState(_ s: MTLComputePipelineState)
    func setBuffer(_ b: MTLBuffer?, offset: Int, index: Int)
    func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int)
    func dispatchThreadgroups(_ g: MTLSize, threadsPerThreadgroup: MTLSize)
    func dispatchThreads(_ t: MTLSize, threadsPerThreadgroup: MTLSize)
    func endEncoding()
}
public protocol MTLCommandBuffer: AnyObject {
    func makeComputeCommandEncoder() -> MTLComputeCommandEncoder?
    func commit(); func waitUntilCompleted(); var error: Error? { get } }
public protocol MTLCommandQueue: AnyObject {
    func makeCommandBuffer() -> MTLCommandBuffer?; func addResidencySet(_ s: MTLResidencySet) }
public protocol MTLDevice: AnyObject {
    var name: String { get }
    var hasUnifiedMemory: Bool { get }
    func supportsFamily(_ f: MTLGPUFamily) -> Bool
    func makeCommandQueue() -> MTLCommandQueue?
    func makeLibrary(source: String, options: MTLCompileOptions?) throws -> MTLLibrary
    func makeComputePipelineState(function: MTLFunction) throws -> MTLComputePipelineState
    func makeBuffer(length: Int, options: MTLResourceOptions) -> MTLBuffer?
    func makeBuffer(bytes: UnsafeRawPointer, length: Int, options: MTLResourceOptions) -> MTLBuffer?
    func makeResidencySet(descriptor: MTLResidencySetDescriptor) throws -> MTLResidencySet
}
public func MTLCreateSystemDefaultDevice() -> MTLDevice? { nil }
// Darwin-only libc pieces used by the host code
public let F_NOCACHE: Int32 = 48
public func sysctlbyname(_ n: UnsafePointer<CChar>, _ o: UnsafeMutableRawPointer?, _ l: UnsafeMutablePointer<Int>?,
                         _ nv: UnsafeMutableRawPointer?, _ nl: Int) -> Int32 { -1 }
extension Bundle { public static var module: Bundle { .main } }

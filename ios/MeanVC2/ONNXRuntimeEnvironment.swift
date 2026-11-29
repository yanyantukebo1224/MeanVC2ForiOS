import Foundation

// Keep the streaming host loop's concise names while using the app-owned
// Objective-C++ adapter over ONNX Runtime's public C API.
typealias ORTValue = MeanVC2ORTValue
typealias ORTSession = MeanVC2ORTSession

final class ONNXRuntimeEnvironment {
    static func makeSession(modelURL: URL, threads: Int = 2) throws -> ORTSession {
        try MeanVC2ORTSession(modelPath: modelURL.path, threads: threads)
    }
}

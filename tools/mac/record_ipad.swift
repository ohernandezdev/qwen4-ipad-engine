// Record the screen of the iPad connected to this Mac over USB (like QuickTime's "New Movie Recording"),
// so the app on the iPad does no extra work while it is filmed.
//   swiftc -O record_ipad.swift -o record_ipad && ./record_ipad <seconds> <out.mov>
import AVFoundation
import CoreMediaIO

final class Rec: NSObject, AVCaptureFileOutputRecordingDelegate {
    let done = DispatchSemaphore(value: 0)
    func fileOutput(_ o: AVCaptureFileOutput, didFinishRecordingTo url: URL, from c: [AVCaptureConnection], error: Error?) {
        print(error.map { "[rec] finished with: \($0.localizedDescription)" } ?? "[rec] saved \(url.path)")
        done.signal()
    }
}

let secs = Double(CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "60") ?? 60
let out = URL(fileURLWithPath: CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "ipad.mov")

// iOS devices appear as capture devices only after this CoreMediaIO switch is on in this process
var prop = CMIOObjectPropertyAddress(mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyAllowScreenCaptureDevices),
                                     mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
                                     mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain))
var allow: UInt32 = 1
CMIOObjectSetPropertyData(CMIOObjectID(kCMIOObjectSystemObject), &prop, 0, nil, UInt32(MemoryLayout<UInt32>.size), &allow)

print("[rec] camera authorization: \(AVCaptureDevice.authorizationStatus(for: .video).rawValue) (3 = authorized)")
if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
    let s = DispatchSemaphore(value: 0)
    AVCaptureDevice.requestAccess(for: .video) { ok in print("[rec] access granted: \(ok)"); s.signal() }
    s.wait()
}
var device: AVCaptureDevice?
for _ in 0..<30 {
    let found = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .muxed, position: .unspecified).devices
    if let d = found.first { device = d; break }
    RunLoop.current.run(until: Date().addingTimeInterval(0.5))
}
guard let device else { print("[rec] no iOS screen device found"); exit(2) }
print("[rec] device model: \(device.modelID)")
let session = AVCaptureSession()
guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else { print("[rec] cannot open device"); exit(3) }
session.addInput(input)
let file = AVCaptureMovieFileOutput()
session.addOutput(file)
session.startRunning()
try? FileManager.default.removeItem(at: out)
let rec = Rec()
file.startRecording(to: out, recordingDelegate: rec)
print("[rec] recording \(Int(secs)) s")
RunLoop.current.run(until: Date().addingTimeInterval(secs))
file.stopRecording()
_ = rec.done.wait(timeout: .now() + 10)
session.stopRunning()

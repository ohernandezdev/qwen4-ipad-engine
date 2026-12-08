import XCTest
import Foundation
@testable import Qwen4Core

final class ReportTests: XCTestCase {
    func testMeasurementsReplaceOnlyMeasuredFields() throws {
        let json = """
        {"version":1,"job":"x","probes":{"env":{"os_proc_available_memory":5285329864},
         "experts":{"GBps":1.25},"engram":{"reads_per_s":20000},"seq":{"GBps":1.7}}}
        """
        let m = try DeviceMeasurements(base: .iPadM4_8GB_256GB, resultJSON: Data(json.utf8))
        XCTAssertEqual(m.profile.flashBandwidth, 1.25e9)
        XCTAssertEqual(m.profile.flashIOPS, 20000)
        XCTAssertEqual(m.profile.appBudgetBytes, 5_285_329_864)
        XCTAssertEqual(m.profile.ramBandwidth, 120e9)        // no Metal probe: default kept
        XCTAssertEqual(m.measuredFields.count, 3)
    }

    func testTablesRender() throws {
        let inv = try Fixtures.inventory("UD-IQ1_S")
        let e = try Fixtures.engram(config: inv.config)
        let p = MemoryPlanner(model: inv, engram: e).plan(.expertStream, device: .iPadM4_8GB_256GB)
        let t = PlanReport.markdownTable([("UD-IQ1_S", p)])
        XCTAssertTrue(t.contains("| UD-IQ1_S | ipad-m4-8gb-256gb | expert-stream |"))
        let r = PlanReport.residencyTable(p, model: inv, engram: e)
        XCTAssertTrue(r.contains("| routed_expert |"))
        XCTAssertTrue(r.contains("| flash |"))
    }
}

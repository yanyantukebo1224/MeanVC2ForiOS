#!/usr/bin/env python3
"""Regression tests for the pinned ONNX Runtime C API integration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import check_ort_dependency as checker


VALID_BRIDGE_HEADER = """- (instancetype)initWithFloatData:(NSData *)data
                            shape:(NSArray<NSNumber *> *)shape
                            error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(init(floatData:shape:));

- (instancetype)initWithInt64Data:(NSData *)data
                            shape:(NSArray<NSNumber *> *)shape
                            error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(init(int64Data:shape:));

- (NSData *)floatDataWithError:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(floatData());

- (instancetype)initWithModelPath:(NSString *)modelPath
                           threads:(NSInteger)threads
                             error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(init(modelPath:threads:));

- (NSDictionary<NSString *, MeanVC2ORTValue *> *)runWithInputs:(NSDictionary<NSString *, MeanVC2ORTValue *> *)inputs
                                                   outputNames:(NSArray<NSString *> *)outputNames
                                                         error:(NSError * _Nullable * _Nullable)error;
"""


class DependencyBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "ios/Podspecs").mkdir(parents=True)
        (self.root / "ios/MeanVC2/MeanVC2.xcodeproj").mkdir(parents=True)
        (self.root / ".github/workflows").mkdir(parents=True)

        c_spec = {
            "name": "onnxruntime-c",
            "version": "1.24.3",
            "license": {"type": "MIT"},
            "source": {
                "http": checker.EXPECTED_C_URL,
                "sha256": checker.EXPECTED_C_SHA256,
            },
            "vendored_frameworks": "onnxruntime.xcframework",
            "source_files": "Headers/*.h",
            "public_header_files": "Headers/*.h",
        }
        (self.root / "ios/Podspecs/onnxruntime-c.podspec.json").write_text(
            json.dumps(c_spec), encoding="utf-8"
        )
        (self.root / "ios/Podfile").write_text(
            "target 'MeanVC2' do\n"
            "  pod 'onnxruntime-c', :podspec => 'Podspecs/onnxruntime-c.podspec.json'\n"
            "end\n",
            encoding="utf-8",
        )
        (self.root / ".github/workflows/ios-build.yml").write_text(
            "cd ios\n"
            "pod install\n"
            'grep -F "onnxruntime-c (1.24.3)" Podfile.lock\n'
            "test -f Pods/Headers/Public/onnxruntime-c/onnxruntime_c_api.h\n"
            "test -d Pods/onnxruntime-c/onnxruntime.xcframework\n",
            encoding="utf-8",
        )
        (self.root / "ios/MeanVC2/MeanVC2ORTBridge.h").write_text(
            VALID_BRIDGE_HEADER, encoding="utf-8"
        )
        (self.root / "ios/MeanVC2/MeanVC2ORTBridge.mm").write_text(
            '#import <onnxruntime_c_api.h>\n'
            "OrtGetApiBase(); CreateEnv; CreateSession; "
            "CreateTensorWithDataAsOrtValue; "
            "api->SetIntraOpNumThreads(options, (int)boundedThreads); "
            "api->SetInterOpNumThreads(options, 1); "
            "api->SetExecutionMode(options, ORT_SEQUENTIAL); "
            "api->SetGraphOptimizationLevel(options, ORT_ENABLE_ALL); "
            "api->Run(; "
            "GetTensorMutableData; ReleaseValue; ReleaseSession;\n"
            "data.length != expectedBytes; _backingData = ownedData;\n",
            encoding="utf-8",
        )
        (self.root / "ios/MeanVC2/MeanVC2-Bridging-Header.h").write_text(
            '#import "MeanVC2ORTBridge.h"\n',
            encoding="utf-8",
        )
        (self.root / "ios/MeanVC2/MeanVC2.xcodeproj/project.pbxproj").write_text(
            "B100 /* MeanVC2ORTBridge.h */\n"
            "A100 /* MeanVC2ORTBridge.mm in Sources */\n",
            encoding="utf-8",
        )
        (self.root / "THIRD_PARTY_NOTICES.md").write_text(
            "MeanVC2ORTBridge.mm is an in-repository adapter. ONNX Runtime is MIT.\n",
            encoding="utf-8",
        )
        (self.root / "ios/README.md").write_text(
            "The active runtime uses the CPU execution provider only.\n"
            "The Core ML execution provider is not enabled.\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_accepts_pinned_c_api_bridge(self) -> None:
        checker.validate(self.root)

    def test_rejects_unpinned_c_archive_digest(self) -> None:
        path = self.root / "ios/Podspecs/onnxruntime-c.podspec.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec["source"]["sha256"] = "0" * 64
        path.write_text(json.dumps(spec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 changed"):
            checker.validate(self.root)

    def test_rejects_objective_c_pod_dependency(self) -> None:
        path = self.root / "ios/Podfile"
        path.write_text(
            path.read_text(encoding="utf-8") + "pod 'onnxruntime-objc'\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unavailable upstream Objective-C"):
            checker.validate(self.root)

    def test_rejects_run_method_without_semicolon(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.h"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "error:(NSError * _Nullable * _Nullable)error;",
                "error:(NSError * _Nullable * _Nullable)error",
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "terminate with a semicolon"):
            checker.validate(self.root)

    def test_accepts_explicit_swift_name_for_throwing_run_method(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.h"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "outputNames:(NSArray<NSString *> *)outputNames\\n"
                "                                                         error:(NSError * _Nullable * _Nullable)error;",
                "outputNames:(NSArray<NSString *> *)outputNames\\n"
                "                                                         error:(NSError * _Nullable * _Nullable)error\\n"
                "    NS_SWIFT_NAME(run(withInputs:outputNames:));",
            ),
            encoding="utf-8",
        )
        checker.validate(self.root)

    def test_rejects_detached_swift_name_attribute(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.h"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "error:(NSError * _Nullable * _Nullable)error\n"
                "    NS_SWIFT_NAME(init(floatData:shape:));",
                "error:(NSError * _Nullable * _Nullable)error;\n"
                "    NS_SWIFT_NAME(init(floatData:shape:));",
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "detached or invalid Swift name"):
            checker.validate(self.root)

    def test_rejects_non_reference_inter_op_thread_count(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.mm"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "api->SetInterOpNumThreads(options, 1)",
                "api->SetInterOpNumThreads(options, 2)",
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "one inter-op thread"):
            checker.validate(self.root)

    def test_rejects_parallel_execution_mode(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.mm"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "api->SetExecutionMode(options, ORT_SEQUENTIAL)",
                "api->SetExecutionMode(options, ORT_PARALLEL)",
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "sequential execution"):
            checker.validate(self.root)

    def test_requires_cpu_only_disclosure(self) -> None:
        path = self.root / "ios/README.md"
        path.write_text("Core ML execution provider is not enabled.\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "README must disclose that the active runtime uses CPU execution only"):
            checker.validate(self.root)

    def test_requires_coreml_disabled_disclosure(self) -> None:
        path = self.root / "ios/README.md"
        path.write_text("CPU execution provider only.\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "README must not imply that weak-linking Core ML enables acceleration"):
            checker.validate(self.root)

    def test_rejects_missing_c_api_header_import(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.mm"
        path.write_text("OrtGetApiBase();\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "public ONNX Runtime C API header"):
            checker.validate(self.root)

    def test_rejects_bridge_not_compiled_by_xcode(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2.xcodeproj/project.pbxproj"
        path.write_text("B100 /* MeanVC2ORTBridge.h */\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not compile"):
            checker.validate(self.root)

    def test_rejects_missing_borrowed_buffer_lifetime_guard(self) -> None:
        path = self.root / "ios/MeanVC2/MeanVC2ORTBridge.mm"
        path.write_text(
            path.read_text(encoding="utf-8").replace("_backingData = ownedData;", ""),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "retain borrowed input tensor storage"):
            checker.validate(self.root)

    def test_rejects_old_codeload_dependency_step(self) -> None:
        path = self.root / ".github/workflows/ios-build.yml"
        path.write_text(
            path.read_text(encoding="utf-8")
            + "https://codeload.github.com/microsoft/onnxruntime/zip/abc\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unavailable upstream source archive"):
            checker.validate(self.root)

    def test_rejects_obsolete_objective_c_podspec(self) -> None:
        (self.root / "ios/Podspecs/onnxruntime-objc.podspec.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "obsolete Objective-C podspec"):
            checker.validate(self.root)


if __name__ == "__main__":
    unittest.main()

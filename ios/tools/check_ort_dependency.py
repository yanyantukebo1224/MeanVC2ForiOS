#!/usr/bin/env python3
"""Validate the pinned ONNX Runtime C/C++ binary and the in-repo C API bridge."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EXPECTED_C_URL = (
    "https://github.com/baijum/ukulele-companion/releases/download/"
    "vendor-onnxruntime-c-1.24.3/pod-archive-onnxruntime-c-1.24.3.zip"
)
EXPECTED_C_SHA256 = "b7eedc45932bac758ffd057cac0feb3f682269e47750b159e4c865145cbf0a8e"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(root: Path) -> None:
    c_spec = json.loads(
        (root / "ios/Podspecs/onnxruntime-c.podspec.json").read_text(encoding="utf-8")
    )
    podfile = (root / "ios/Podfile").read_text(encoding="utf-8")
    workflow = (root / ".github/workflows/ios-build.yml").read_text(encoding="utf-8")
    bridge_source = (root / "ios/MeanVC2/MeanVC2ORTBridge.mm").read_text(encoding="utf-8")
    bridge_header = (root / "ios/MeanVC2/MeanVC2ORTBridge.h").read_text(encoding="utf-8")
    bridging_header = (root / "ios/MeanVC2/MeanVC2-Bridging-Header.h").read_text(encoding="utf-8")
    project = (root / "ios/MeanVC2/MeanVC2.xcodeproj/project.pbxproj").read_text(encoding="utf-8")
    notices = (root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    require(c_spec["name"] == "onnxruntime-c" and c_spec["version"] == "1.24.3",
            "C/C++ pod identity or version changed")
    require(c_spec["license"]["type"] == "MIT", "C/C++ pod license is not MIT")
    require(c_spec["source"]["http"] == EXPECTED_C_URL,
            "C/C++ pod archive URL changed")
    require(c_spec["source"]["sha256"] == EXPECTED_C_SHA256,
            "C/C++ pod archive SHA-256 changed")
    require(c_spec["vendored_frameworks"] == "onnxruntime.xcframework",
            "C/C++ pod no longer vendors the pinned XCFramework")
    require(c_spec.get("public_header_files") == "Headers/*.h",
            "C API headers must be exported as public pod headers")

    require("pod 'onnxruntime-c'" in podfile,
            "Podfile does not include the pinned C/C++ podspec")
    require("onnxruntime-objc" not in podfile,
            "Podfile must not depend on the unavailable upstream Objective-C source archive")
    require('#import "MeanVC2ORTBridge.h"' in bridging_header,
            "Swift bridging header does not import the in-repository C API adapter")
    require("#import <onnxruntime_c_api.h>" in bridge_source,
            "Objective-C++ adapter does not import the public ONNX Runtime C API header")

    # NS_SWIFT_NAME is an attribute on the method declaration, so it must
    # precede that declaration's terminating semicolon (not follow it as a
    # standalone top-level token).
    swift_name_declarations = (
        (
            r"initWithFloatData:[\s\S]*?error:\(NSError \* _Nullable \* _Nullable\)error\s+"
            r"NS_SWIFT_NAME\(init\(floatData:shape:\)\);",
            "Float tensor initializer has a detached or invalid Swift name",
        ),
        (
            r"initWithInt64Data:[\s\S]*?error:\(NSError \* _Nullable \* _Nullable\)error\s+"
            r"NS_SWIFT_NAME\(init\(int64Data:shape:\)\);",
            "Int64 tensor initializer has a detached or invalid Swift name",
        ),
        (
            r"floatDataWithError:\(NSError \* _Nullable \* _Nullable\)error\s+"
            r"NS_SWIFT_NAME\(floatData\(\)\);",
            "Float output accessor has a detached or invalid Swift name",
        ),
        (
            r"initWithModelPath:[\s\S]*?error:\(NSError \* _Nullable \* _Nullable\)error\s+"
            r"NS_SWIFT_NAME\(init\(modelPath:threads:\)\);",
            "Session initializer has a detached or invalid Swift name",
        ),
    )
    for pattern, message in swift_name_declarations:
        require(re.search(pattern, bridge_header) is not None, message)
    require(
        re.search(r";\s*NS_SWIFT_NAME\(", bridge_header) is None,
        "NS_SWIFT_NAME must precede the method declaration semicolon",
    )

    run_declaration = re.search(
        r"runWithInputs:[\s\S]*?outputNames:[\s\S]*?"
        r"error:\(NSError \* _Nullable \* _Nullable\)error\s*"
        r"(?:NS_SWIFT_NAME\(run\(withInputs:outputNames:\)\)\s*)?;",
        bridge_header,
    )
    require(
        run_declaration is not None,
        "C API bridge run method must declare its NSError completion parameter and terminate with a semicolon",
    )
    required_api = (
        "OrtGetApiBase",
        "CreateEnv",
        "CreateSession",
        "CreateTensorWithDataAsOrtValue",
        "SetIntraOpNumThreads",
        "SetInterOpNumThreads",
        "SetExecutionMode",
        "SetGraphOptimizationLevel",
        "api->Run(",
        "GetTensorMutableData",
        "ReleaseValue",
        "ReleaseSession",
    )
    for symbol in required_api:
        require(symbol in bridge_source, f"C API adapter is missing {symbol}")
    require("data.length != expectedBytes" in bridge_source,
            "C API adapter must reject tensor byte-count mismatches")
    require("_backingData = ownedData" in bridge_source,
            "C API adapter must retain borrowed input tensor storage")
    require("api->SetInterOpNumThreads(options, 1)" in bridge_source,
            "C API sessions must use one inter-op thread to match the Python reference")
    require("api->SetExecutionMode(options, ORT_SEQUENTIAL)" in bridge_source,
            "C API sessions must use sequential execution to match the Python reference")
    require("api->SetGraphOptimizationLevel(options, ORT_ENABLE_ALL)" in bridge_source,
            "C API sessions must enable the same graph optimization level as the reference")

    readme = (root / "ios/README.md").read_text(encoding="utf-8")
    require("CPU execution provider only" in readme,
            "README must disclose that the active runtime uses CPU execution only")
    require("Core ML execution provider is not enabled" in readme,
            "README must not imply that weak-linking Core ML enables acceleration")

    require("MeanVC2ORTBridge.h" in project,
            "Xcode project does not reference the C API bridge header")
    require("MeanVC2ORTBridge.mm in Sources" in project,
            "Xcode app target does not compile the Objective-C++ C API bridge")

    require("pod install" in workflow, "iOS workflow does not install CocoaPods dependencies")
    require('grep -F "onnxruntime-c (1.24.3)" Podfile.lock' in workflow,
            "iOS workflow does not verify the pinned C/C++ pod version")
    require("Pods/Headers/Public/onnxruntime-c/onnxruntime_c_api.h" in workflow,
            "iOS workflow does not verify that the public C API header was installed")
    require("Pods/onnxruntime-c/onnxruntime.xcframework" in workflow,
            "iOS workflow does not verify the vendored XCFramework")
    require("onnxruntime-objc" not in workflow,
            "iOS workflow still depends on the upstream Objective-C pod")
    require("codeload.github.com/microsoft/onnxruntime" not in workflow,
            "iOS workflow still downloads the unavailable upstream source archive")

    require("onnxruntime-objc.podspec.json" not in podfile,
            "Podfile still references the obsolete Objective-C podspec")
    require(not (root / "ios/Podspecs/onnxruntime-objc.podspec.json").exists(),
            "obsolete Objective-C podspec must be removed")
    require("MeanVC2ORTBridge.mm" in notices and "MIT" in notices,
            "third-party notices must identify the C API adapter and ONNX Runtime license")

    print(
        "ONNX Runtime dependency OK: SHA-256-pinned 1.24.3 XCFramework; "
        "in-repository Objective-C++ bridge uses the public C API."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    args = parser.parse_args()
    try:
        validate(args.repo_root.resolve())
    except (AssertionError, KeyError, OSError, ValueError) as error:
        raise SystemExit("ONNX Runtime dependency check failed: " + str(error)) from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

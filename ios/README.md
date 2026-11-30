# MeanVC2 for iOS

Native SwiftUI app with a Swift streaming host loop and ONNX Runtime for the
published MeanVC2 120ms_40ms graph set.

## Active implementation

- SwiftUI reference-audio picker and model status UI
- ONNX Runtime 1.24.3: C/C++ XCFramework pinned to a SHA-256-verified transport mirror; a small in-repository Objective-C++ adapter calls the public ONNX Runtime C API, so no separate upstream Objective-C source archive is needed
- SHA-256-verified model downloader pinned to a fixed Hugging Face revision
- Native Swift streaming host loop: fbank, Fast-U2++ ASR, BN interpolation,
  DiT flow-matching steps with per-layer KV caches, and Vocos waveform output
- Optional WavLM-Large + ECAPA speaker encoder for reference-voice registration
- Shared speaker-vector validation rejects wrong dimensions, non-finite values and zero/negligible-energy embeddings at both WavLM output and GTM ingress; it does not renormalize the reference vector
- AVFoundation audio-file decoding, mono downmix and 16 kHz resampling
- CI-only iPhone Simulator smoke test, enabled by a one-shot marker file
  created in the installed app's Documents directory; it uses a deterministic
  non-zero non-speech fixture, synthetic normalized speaker conditioning, and
  non-zero diffusion noise (not a perceptual or real-speaker quality test)
- DiT mean-flow defaults to two ODE steps, matching the Python reference
  runtime's `N = 2` schedule for the 120ms_40ms profile

## Model profile

The current ONNX graph set is the 120ms_40ms profile: 160 ms input chunks,
120 ms output chunks and 40 ms look-ahead. The first converted audio is expected
after the initial streaming context has accumulated. This is not the earlier
40ms_40ms Core ML prototype.

The conversion graphs are downloaded on first launch (roughly 74 MB total,
including the GTM graph). The optional speaker encoder is downloaded only when
a reference voice is registered (roughly 387 MB). After these assets are present,
model inference is offline. Reference recordings are limited to 3–20 seconds; source duration is checked from file metadata before decoding to bound transient audio memory and match the exporter's published speaker-encoder validation range.

## Quantization and quality status

The active pack uses FP32 fbank/GTM graphs and INT8 ASR, DiT and Vocos graphs;
the optional WavLM-Large + ECAPA speaker graph is also INT8. This is the
memory-oriented export variant, not a claim of parity with the FP32 model.
The exporter maintainer reports about 5.7 dB log-spectral distance for the
INT8 conversion graphs in its own comparison and notes that INT8 output can
vary with ONNX Runtime versions. This app pins ONNX Runtime 1.24.3; the
exporter's published INT8 listening result is not a device-quality guarantee.
No perceptual-quality or speaker-similarity claim is made until real speech
has been tested on the target iPhone against the pinned Python reference.

## Execution provider and threading

The active ONNX Runtime sessions currently use the **CPU execution provider only**.
The pod weak-links the Core ML framework, but the **Core ML execution provider is
not enabled** in the session options; weak-linking alone does not activate
Core ML or Metal acceleration. No GPU acceleration is claimed.

Session options are aligned with the pinned Python reference runner:
intra-op threads default to 2, inter-op threads are fixed at 1, execution mode
is `ORT_SEQUENTIAL`, and graph optimization is `ORT_ENABLE_ALL`. Core ML
execution-provider enablement is a separate optimization task; it must be
measured on supported devices and checked for graph partitioning, CPU fallback,
and numerical parity before becoming the active path.

## Build

Install CocoaPods (if needed), then run `cd ios && pod install`. Open
`ios/MeanVC2.xcworkspace` in Xcode. The Podfile installs only the local
`onnxruntime-c` podspec, whose XCFramework archive is pinned by SHA-256. The
app's `MeanVC2ORTBridge.mm` adapter uses the public
`onnxruntime_c_api.h` header exported by that pod; the Swift bridging header
imports the app-owned adapter. This avoids a separate upstream Objective-C
wrapper source download while retaining the ONNX Runtime 1.24.3 C API.

## Verification status

- Earlier Vocos Core ML spectral export and native iSTFT parity: passed; retained
  as diagnostics, no longer the active runtime path
- ONNX model checksums: pinned and checked before model files are accepted
- Native Swift ONNX streaming implementation and in-repository C API bridge:
  integrated; the CocoaPods build, Simulator smoke test and Python numerical-parity
  check are still pending
- Target speaker extraction: integrated; awaiting device-side verification
- Live microphone capture, resampling and playback via AVAudioEngine: wired to
  the UI; stream caches reset on each start, input work is bounded, and the
  scheduled playback queue is capped at 600 ms
- If an input tap buffer must be dropped under overload, the next accepted
  buffer marks a discontinuity: partial input is discarded, ASR/DiT/Vocos
  caches reset, and pre-gap scheduled playback is flushed
- Audio interruption and route-change notifications: automatic restart is
  implemented when iOS indicates resumption is allowed; not yet device-tested
- Audio interruption / route-change recovery, queue-drop behavior, sustained
  latency, peak memory and thermal behavior: not yet verified on hardware
- Real-time end-to-end conversion with a real registered speaker embedding:
  not yet verified
- Physical iPhone performance, thermal behavior, memory use and audio quality:
  not yet verified
- Signed IPA: not yet produced

## Model provenance and licenses

See the repository root `THIRD_PARTY_NOTICES.md`. The conversion graphs are
Apache-2.0. The optional WavLM-Large + ECAPA speaker encoder is separately
licensed CC BY-SA 3.0. Only register voices with the speaker's permission.

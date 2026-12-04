#!/usr/bin/env python3
"""Regression checks for deterministic diffusion-noise injection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "ios/MeanVC2/MeanVC2ONNXStream.swift").read_text(encoding="utf-8")

def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("Noise injection regression failed: " + message)

require("var x = try gaussianNoise(count: frameCount * 80)" in SOURCE,
        "DiT must propagate noise-provider validation errors")
require("private func gaussianNoise(count: Int) throws -> [Float]" in SOURCE,
        "noise generation must be throwing")
require("guard supplied.count == count else" in SOURCE,
        "injected noise must have the exact requested element count")
require(r"supplied.allSatisfy\(\\.isFinite\)" in SOURCE,
        "injected noise must reject NaN and infinity")
require("return supplied" in SOURCE,
        "valid deterministic noise must be used verbatim")
print("Diffusion-noise injection checks passed (5 assertions)")

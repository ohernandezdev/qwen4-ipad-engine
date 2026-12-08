#!/bin/sh
# Type-check Sources/Qwen4Metal on Linux against tools/metal-stub (NOT the real SDK).
set -e
cd "$(dirname "$0")/.."
swift build --target Qwen4Core >/dev/null
BIN=$(swift build --show-bin-path)   # module layout differs across Swift versions
OUT=.build/metal-stub; mkdir -p "$OUT"
swiftc -emit-module -module-name Metal -parse-as-library tools/metal-stub/Metal.swift -emit-module-path "$OUT/Metal.swiftmodule"
swiftc -typecheck -swift-version 5 -module-name Qwen4Metal -I "$OUT" -I "$BIN" -I "$BIN/Modules" Sources/Qwen4Metal/*.swift
echo "Qwen4Metal type-checks against the Metal stub"

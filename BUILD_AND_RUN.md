# Build and run on the iPad

Reference device: iPad Pro 11" M4 (A2836), **8 GB RAM**, iPadOS 27.2.1, the only device
measured so far. The app is built on a Mac and installed over USB.

## What you need

- A Mac with Xcode 16 or later, signed in with an Apple ID (a free personal team works).
- [XcodeGen](https://github.com/yonaskolb/XcodeGen): `brew install xcodegen`.
- Rust with the iOS target: `rustup target add aarch64-apple-ios`.
- The iPad on USB, with Developer Mode on (Settings > Privacy & Security > Developer Mode)
  and Auto-Lock off while you run benches (a locked iPad refuses `devicectl` launches).
- Free space on the iPad for the models: 5.1 GB for Nemotron 3.5 Bolt E4B, 21.3 GB for
  Qwen4-35B-A3B.

## Build and install

```sh
cd ios
# set DEVELOPMENT_TEAM, bundleIdPrefix and PRODUCT_BUNDLE_IDENTIFIER in project.yml to your own
xcodegen generate
xcrun devicectl list devices            # the iPad's identifier for --device, its UDID for xcodebuild
xcodebuild -project Q4App.xcodeproj -scheme Q4App -configuration Release \
  -destination "id=<iPad UDID>" -allowProvisioningUpdates build
xcrun devicectl device install app --device <device> \
  ~/Library/Developer/Xcode/DerivedData/Q4App-*/Build/Products/Release-iphoneos/Turbina.app
```

The Xcode build runs `cargo build --release --target aarch64-apple-ios -p q4ffi` first
(a pre-build script in `project.yml`) and links the Rust library into the app. The Metal
kernels are compiled from source when the app starts, so there is no Metal build step.

The app asks for two entitlements, `increased-memory-limit` and
`extended-virtual-addressing`. Without them the 35B model does not fit.

## Models

Each model goes into the app's Documents folder, under the file name the app looks for.

```sh
copy() {  # copy <local file> <name in Documents>
  xcrun devicectl device copy to --device <device> --domain-type appDataContainer \
    --domain-identifier <bundle id> --source "$1" --destination "Documents/$2"
}

# NVIDIA Nemotron 3.5 Bolt E4B (5.06 GB, ~2.5 min over USB)
R=b738967d6da3441a7d1c71fcec15e49e32e16ecd
curl -fLO https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/$R/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
sha256sum NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
# 84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6
copy NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf nemotron-e4b.gguf

# Qwen4-35B-A3B, UD-IQ1_S (two files, 21.3 GB)
R=252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c
for p in 1 2; do f=Qwen4-35B-A3B-UD-IQ1_S-0000$p-of-00002.gguf
  curl -fL -C - --retry 5 -O https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$R/UD-IQ1_S/$f; done
sha256sum Qwen4-35B-A3B-UD-IQ1_S-0000*-of-00002.gguf   # in order:
# 4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee
# 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
copy Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf main.gguf
copy Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf engram.gguf
```

Any other single-file model the engine supports (Qwen3.5, Gemma 4) can go in under its own
name and be picked with `--model <file.gguf>`.

## Run

Open Turbina on the iPad to chat. With more than one model in Documents, a picker comes
first. From the Mac, `xcrun devicectl device process launch --console --device <device> <bundle id> <args>`:

| arguments | what it does |
|---|---|
| (none) | interactive chat |
| `--demo` | four short scripted questions, typed and answered on screen |
| `--demo --tasks` | five everyday tasks (email, trip, shell error, budget, recipe in Spanish) |
| `--pause <s>` | with `--demo`: wait after loading, before the first question |
| `--bench --ids <id,id,...>` | greedy decode of 64 tokens; the `[bench-json]` console line has tok/s, the tokens and the top-5 log-probs |
| `--model qwen4` / `--model <file.gguf>` | forces one model (default: Nemotron when present) |

Bench prompts used for the README numbers ("The iPad Pro has an M4 chip and 8 GB of unified
memory. Running a large language model locally on it is hard because"):

- Nemotron / Gemma 4 ids: `2,818,28610,1255,815,614,587,236812,20684,532,236743,236828,26968,529,44623,6571,236761,41854,496,2455,5192,2028,16445,580,625,563,2651,1547`
- Qwen4-35B: the built-in 69-token prompt (no `--ids`).

## Record the screen

`tools/mac/record_ipad.swift` records the iPad's screen from the Mac over USB, without the
app spending GPU time on it:

```sh
swiftc -O tools/mac/record_ipad.swift -o /tmp/record_ipad
/tmp/record_ipad 120 demo.mov   # seconds, output file
```

Start it after the model has loaded (the console prints `[boot] memory`): a recording
running while 3 GB of weights are paged in stopped early in our runs. `--pause 4` gives the
recorder time to start before the first question.

## Without the iPad

- On a Mac: `cd native && cargo build --release -p q4cli`, then
  `target/release/q4cli <model.gguf> - <ids> 32 0` (bench, same JSON) or
  `target/release/q4cli chat <model.gguf> - "question" ["question" ...]`. For Qwen4-35B pass
  the engram file instead of `-` and an expert-cache size in MB as the last bench argument.
- On Linux: `cd native && cargo test -p q4core` (GGUF parsing, configs, tokenizers, CPU
  dequant). The real-model tests run when these point at GGUF files: `Q4_GEMMA4`,
  `Q4_QWEN35`, `Q4_MAIN` + `Q4_ENGRAM`. `swift test` covers the Swift GGUF parser and memory
  planner.

## History

Phases 1 to 3 ran Qwen4-35B-A3B from Python inside the a-Shell app, with Metal reached
through `ctypes` and no Mac at all (12.65 tok/s). That engine was replaced by the Rust one
and removed from the tree; it is in the git history up to commit `b80f6c1`. Its measurements
are still in `bench-results/` and `docs/RESULTS.md`.

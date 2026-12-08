# Contributing

Turbina has been measured on one device so far: an iPad Pro 11" M4 with 8 GB of RAM.
The most useful contribution is **a measured run on hardware we have not covered yet**. Next
most useful is a change that makes decoding faster without changing the tokens.

## What helps most

| Contribution | Why it matters |
|---|---|
| A run on a 16 GB iPad Pro (M4 or later) | Most Qwen4-35B experts fit in RAM there; still unmeasured |
| A run on an iPad Air / mini, or an M1–M3 iPad | Shows where the 8 GB design breaks down |
| Qwen3.5 on the iPad, Gemma 4 E2B / E4B anywhere | Supported by the engine, not measured yet |
| Faster prefill | The first answer of Qwen4-35B waits ~23 s for a 223-token prompt |
| Kernels that handle several tokens per dispatch | Faster prefill, and speculative decoding with the MTP head |
| New quant types | A kernel in `Qwen4MatVec.metal` plus a CPU dequant in `native/q4core/src/quant.rs` |

## Sharing a device result

1. Build and install the app ([BUILD_AND_RUN.md](BUILD_AND_RUN.md)) and copy a model into its
   Documents folder.
2. Run the bench: `xcrun devicectl device process launch --console --device <device> <bundle id> --bench --model <file.gguf> --ids <prompt ids>`.
   The JSON report is the `[bench-json]` line on the console.
3. Record 10 to 60 s of the screen with the tok/s visible, for example `--demo --tasks`
   recorded from a Mac with `tools/mac/record_ipad.swift`.
4. Open an issue with the **Device result** template, or a PR that adds
   `bench-results/<your-run>/result.json` and a line in the README table.

A result counts when it includes the device model number (Settings > General > About >
Model Number, e.g. A2836), the RAM, the iPadOS version, the GGUF file and its revision, the
exact launch arguments and the bench JSON.

## Never include

- Device identifiers: UDID, serial number, ECID, IMEI. `devicectl` output contains them: copy
  only the `[bench-json]` line.
- Your device name or hostname, your Apple ID or team ID, e-mail addresses, home directory
  paths, Wi-Fi names, IP or MAC addresses.
- In screen recordings: notifications, other apps, the Control Center, or anything personal
  on screen. Turn on Do Not Disturb before recording.
- Model weights. Link the Hugging Face revision instead.

## Code changes

- Keep tokens identical. Any speed change must decode **the same greedy tokens** as before;
  new architectures are checked against llama.cpp (`docs/VALIDATION.md`).
- Measure on the device. Paste the bench JSON before and after, and interleave A/B runs
  (thermals skew single runs).
- Tests on Linux: `cargo test` in `native/` (the real-model tests run when their `Q4_*`
  environment variables point at GGUF files) and `swift test`.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).

By contributing you agree that your contribution is licensed under the MIT license of this
repository.

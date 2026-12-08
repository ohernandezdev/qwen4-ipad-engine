# Contributing

This engine has been measured on one device so far: an iPad Pro 11" M4 with 8 GB of RAM.
The most useful contribution is **a measured run on hardware we have not covered yet**. Next
most useful is a change that makes decoding faster without changing the tokens.

## What helps most

| Contribution | Why it matters |
|---|---|
| A run on a 16 GB iPad Pro (M4 or later) | Most experts fit in RAM there. Our estimate is about 17 tok/s, still unmeasured |
| A run on an iPad Air / mini, or an M1–M3 iPad | Shows where the 8 GB design breaks down |
| A native Swift/Metal host for `engine/forward_gpu.py` | Removes about 29 ms/token of Python and sync overhead (README, Phase 3 verdict) |
| Kernels that handle several tokens per dispatch, or faster MTP verification | Makes speculative decoding pay off (it already accepts 2.78 tokens per step) |
| Quants other than UD-IQ1_S / UD-IQ1_M | New tables in `Qwen4QuantTables.metal` plus `engine/check_kernels.py` coverage |

## Sharing a device result

1. Follow [BUILD_AND_RUN.md](BUILD_AND_RUN.md) (one-time device setup, model download, push),
   then run the decode bench: `tools/bench_decode.sh <your-run>`. It uses the phase-2 prompt
   and 64 new tokens (`NPRED=256` for longer).
2. The bench pulls its output into `bench-results/<your-run>/`.
3. **Scrub it:** `python3 tools/scrub.py bench-results/<your-run> --name "<device name>" --write`.
   Then run it once more without `--write`. It must print no findings and exit with 0.
4. Record a short GIF or MP4 (10 to 60 s) with the tok/s visible:
   - a terminal recording (`asciinema rec` then `agg`, see BUILD_AND_RUN "Record the mini demo");
   - or an iPadOS screen recording of a-Shell.
5. Open an issue with the **Device result** template, or a PR that adds your
   `bench-results/<your-run>/` folder and a line in the README table.

A result counts when it includes:

- the device model number (Settings > General > About > Model Number, e.g. A2836), the RAM,
  and the iPadOS version;
- the quant, the stream mode and the exact command line;
- `result.json` (decoded tokens, top log-probs, tok/s) and `progress.jsonl`;
- the thermal state during the run (`bench_decode.sh` prints it).

## Never include

- Device identifiers: UDID, serial number, ECID, IMEI. `tools/scrub.py` catches the common
  formats. Check by hand anyway.
- Your device name or hostname, your Apple ID, e-mail addresses, home directory paths, Wi-Fi
  names, IP or MAC addresses.
- In screen recordings: notifications, other apps, the Control Center, or anything personal
  on screen. Turn on Do Not Disturb before recording.
- API keys or tokens. The demo uses the dummy key `local`, so keep it that way.
- Model weights. Link the Hugging Face revision instead (BUILD_AND_RUN lists the files).

## Code changes

- Keep tokens identical. Any speed change must decode **the same tokens** as before, with
  the same top-5 log-probs to 3 decimals as the Linux f32 reference (`docs/VALIDATION.md`). Kernels
  must pass `engine/check_kernels.py` on the device.
- Measure on the device. Paste `result.json` before and after, and interleave A/B runs
  (thermals and USB activity skew single runs).
- Tests on Linux: `swift test` and `python3 -m unittest discover -s tests`. CI runs both.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).

By contributing you agree that your contribution is licensed under the MIT license of this
repository.

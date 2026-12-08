# Public release of qwen4-ipad-engine

## Goal
Publish the repo, ready for outside contributions: device results with a GIF or recording,
nothing personal, enough to reproduce.

## Scope
- Audit the full git history for secrets and personal data before publishing.
- LICENSE (MIT), CONTRIBUTING.md, device-result issue template, tools/scrub.py with tests,
  demo GIF and a measured summary at the top of the README.
- Independent red-team of the release, then fixes.

## Evidence
- Red-team found a real device UDID in an early version of tests/test_scrub.py and a local
  home path in an oracle JSON. Both were removed from the published history (rewritten
  before the first public push). Test data is now synthetic.
- README claims checked against bench-results (decode 12.65/13.45 tok/s, MTP 8.7-10.4 tok/s,
  88% expert hits during decode); prefill and correctness wording narrowed to what was measured.
- Reproducibility fixes: --create-dirs for the model download, sha256 check, required tool
  versions, pull --out, agg --idle-time-limit for a real-time recording.

## Next step
Collect device results from contributors (16 GB iPads first).

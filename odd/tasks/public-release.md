# Public release of qwen4-ipad-engine

## Goal
Make the repo public, ready for outside contributions (device results with a GIF/recording,
nothing sensitive but enough to reproduce), and prepare an announcement thread.

## Scope
- Audit the full git history for secrets and personal data before flipping visibility.
- LICENSE (MIT), CONTRIBUTING.md, device-result issue template, tools/scrub.py (redacts paths,
  device IDs, IPs, emails from bench output), demo GIF at the top of the README.
- Independent red-team of the public-readiness state.
- Merge PR #3, flip visibility, announce.

## Evidence
- History audit: no tokens/keys, no UDID/serial/ECID, no third-party data. Only
  a local home path in one oracle JSON (redacted in HEAD). Commit email already public in other repos.

## Next step
Red-team, merge, flip, hand off.

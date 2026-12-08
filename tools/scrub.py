#!/usr/bin/env python3
"""Find and redact personal data in benchmark output before you share it.

  python3 tools/scrub.py bench-results/my-run            # report only
  python3 tools/scrub.py bench-results/my-run --write    # redact in place
  python3 tools/scrub.py out/ --name "Ana's iPad" --write

What it redacts: home directories (/home/<user>, /Users/<user>), iOS app container
paths, Apple device identifiers (UDID/ECID-style), MAC addresses, IPv4 addresses other
than loopback, e-mail addresses, and any extra strings passed with --name (device
name, hostname, your name). Timings, token ids, log-probs, routes and memory numbers
are left alone: those are what makes a result reproducible.

Exit status: 0 if nothing was found (or everything was redacted with --write), 1 if
findings remain. Text files only; binary files are skipped and listed.
"""
import argparse
import os
import re
import sys

PATTERNS = [
    ("home path", re.compile(r"(/home/|/Users/)(?!USER\b)[^/\s\"']+"), r"\1USER"),
    ("iOS container", re.compile(r"/(?:private/)?var/mobile/Containers/(?:Data|Shared)/[A-Za-z]+/[0-9A-Fa-f-]{36}"),
     "<APP_CONTAINER>"),
    ("device id", re.compile(r"\b0000[0-9]{4}-[0-9A-Fa-f]{16}\b"), "<DEVICE_ID>"),
    ("device id", re.compile(r"(?i)(\"?(?:udid|uniquedeviceid|serialnumber|serial|ecid)\"?\s*[:=]\s*\"?)[0-9A-Za-z-]{8,}"),
     r"\1<DEVICE_ID>"),
    ("MAC address", re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b"), "<MAC>"),
    ("IPv4", re.compile(r"\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:25[0-5]|2[0-4]\d|1?\d?\d)"
                        r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b"), "<IP>"),
    ("e-mail", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<EMAIL>"),
]
TEXT_EXT = {".json", ".jsonl", ".txt", ".log", ".md", ".csv", ".cast", ".py", ".sh", ".yml", ".yaml"}


def patterns(names):
    out = list(PATTERNS)
    for n in names:
        out.append(("name", re.compile(re.escape(n), re.IGNORECASE), "<NAME>"))
    return out


def files(paths):
    for p in paths:
        if os.path.isfile(p):
            yield p
        for root, dirs, fs in os.walk(p):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for f in sorted(fs):
                yield os.path.join(root, f)


def scrub_text(text, pats):
    found = []
    for label, rx, repl in pats:
        for m in rx.finditer(text):
            found.append((label, m.group(0)))
        text = rx.sub(repl, text)
    return text, found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--write", action="store_true", help="redact the files in place")
    ap.add_argument("--name", action="append", default=[], help="extra string to redact (repeatable)")
    a = ap.parse_args(argv)
    pats = patterns(a.name)
    remaining, skipped = 0, []
    for f in files(a.paths):
        if os.path.splitext(f)[1].lower() not in TEXT_EXT:
            skipped.append(f)
            continue
        try:
            text = open(f, encoding="utf-8").read()
        except UnicodeDecodeError:
            skipped.append(f)
            continue
        new, found = scrub_text(text, pats)
        if not found:
            continue
        kinds = sorted({k for k, _ in found})
        sample = sorted({v for _, v in found})[:3]
        print(f"{f}: {len(found)} hit(s) [{', '.join(kinds)}] e.g. {sample}")
        if a.write:
            open(f, "w", encoding="utf-8").write(new)
        else:
            remaining += len(found)
    for f in skipped:
        print(f"skipped (not text, check by hand): {f}")
    if remaining:
        print(f"{remaining} finding(s); rerun with --write to redact")
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main())

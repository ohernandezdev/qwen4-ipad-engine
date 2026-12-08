#!/usr/bin/env python3
"""Find and redact personal data in benchmark output before you share it.

  python3 tools/scrub.py bench-results/my-run                          # report only
  python3 tools/scrub.py bench-results/my-run --name "Ana's iPad" --write

What it redacts:
  - home directories (/home/<user>, /Users/<user>, C:\\Users\\<user>), macOS temp
    folders, iOS app container paths;
  - Apple device identifiers (UDID with or without the dash; and serial number, ECID,
    UniqueChipID, DieID, IMEI, MEID when they follow their key);
  - MAC addresses, IPv4 (except loopback and version numbers), IPv6 (except ::1),
    *.local host names;
  - e-mail addresses;
  - API tokens (hf_, ghp_, github_pat_, sk-, xox*-, Bearer);
  - values of keys such as hostname, device name, Wi-Fi SSID, Apple ID, phone number;
  - any extra strings passed with --name (your device name, your name). Straight and
    typographic apostrophes match each other, and JSON-escaped forms match too.

Timings, token ids, log-probs, routes, memory numbers and git/Hugging Face hashes are
left alone: those make a result reproducible.

Text is detected by content, not by extension. Files that are not UTF-8 text (images,
videos, binary plists) cannot be checked. They count as findings unless you pass
--allow-binary after checking them by hand.

Exit status: 0 when nothing is left to fix, 1 when findings remain, 2 on bad usage.
"""
import argparse
import os
import re
import sys

ID_KEYS = r"udid|unique[ _]?device[ _]?id|serial[ _]?number|serial|ecid|unique[ _]?chip[ _]?id|die[ _]?id|imei|meid"
NAME_KEYS = (r"host[ _]?name|device[ _]?name|computer[ _]?name|local[ _]?host[ _]?name|ssid|wi-?fi[ _]?name|"
             r"apple[ _]?id|phone[ _]?number|phone")
KEYED = re.compile(r"(?i)(?<![A-Za-z])(?P<key>" + ID_KEYS + "|" + NAME_KEYS + r")(?P<sep>\"?'?\s*[:=]?\s*)"
                   r"(?P<val>\"[^\"<\n]+\"|'[^'<\n]+'|(?!<)[^\s,;}\]\"'<]+)")
ID_KEY_RX = re.compile(r"(?i)^(?:" + ID_KEYS + r")$")
GENERIC_NAMES = {"ipad", "iphone", "mac", "macbook", "localhost", "device", "user", "admin", "root", "home"}


def _keyed(m):
    key, sep, val = m.group("key"), m.group("sep"), m.group("val")
    inner = val.strip("\"'")
    if ID_KEY_RX.match(key):
        if not re.search(r"\d", inner) or len(inner) < 6:
            return None  # "serial": "dispatch" is not an identifier
    elif not re.search(r"[:=]", sep):
        return None  # prose such as "hostname is" without a separator
    q = val[0] if val[0] in "\"'" else ""
    return f"{key}{sep}{q}<REDACTED>{q}"


def _ipv4(m):
    before = m.string[max(0, m.start() - 12):m.start()].lower()
    if re.search(r"(version|ver|build|v)[\"'\s:=]*$", before):
        return None
    return "<IP>"


# (label, regex, replacement or callable returning a replacement or None to keep)
PATTERNS = [
    ("home path", re.compile(r"(/home/|/Users/)(?!USER\b)[^/\s\"'<]+"), r"\1USER"),
    ("home path", re.compile(r"([A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/))(?!USER\b)[^\\/\s\"'<]+"), r"\1USER"),
    ("temp path", re.compile(r"/(?:private/)?var/folders/[\w+-]{2}/[\w+-]+"), "<TMPDIR>"),
    ("iOS container", re.compile(r"/(?:private/)?var/mobile/Containers/(?:Data|Shared)/[A-Za-z]+/[0-9A-Fa-f-]{36}"),
     "<APP_CONTAINER>"),
    ("device id", re.compile(r"\b0000[0-9]{4}-?[0-9A-Fa-f]{16}\b"), "<DEVICE_ID>"),
    ("token", re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
                         r"sk-[A-Za-z0-9_-]{20,}|xox[abprs]-[A-Za-z0-9-]{10,})"), "<TOKEN>"),
    ("token", re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{16,}"), r"\1<TOKEN>"),
    ("keyed value", KEYED, _keyed),
    ("MAC address", re.compile(r"\b(?:[0-9A-Fa-f]{2}([:-]))(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}\b"), "<MAC>"),
    ("IPv6", re.compile(r"(?<![\w:])(?!::1\b)(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|"
                        r"(?:[0-9A-Fa-f]{1,4}:){1,6}:(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4})(?![\w:])"), "<IP>"),
    ("IPv4", re.compile(r"(?<![\w.])(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:25[0-5]|2[0-4]\d|1?\d?\d)"
                        r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![\w.])"), _ipv4),
    ("host name", re.compile(r"\b[A-Za-z0-9][\w-]*\.local\b"), "<HOST>"),
    ("e-mail", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<EMAIL>"),
]

APOSTROPHES = "'\u2019\u02bc"


def name_regex(name):
    parts = []
    for ch in name:
        if ch in APOSTROPHES:
            parts.append(r"(?:'|\u2019|\u02bc|\\u2019|\\u02bc|\\u0027)")
        elif ch == " ":
            parts.append(r"(?:\s|\\u00a0|\u00a0)")
        else:
            parts.append(re.escape(ch))
    return re.compile("".join(parts), re.IGNORECASE)


def patterns(names):
    return list(PATTERNS) + [("name", name_regex(n), "<NAME>") for n in names]


def files(paths):
    for p in paths:
        if os.path.isfile(p):
            yield p
        for root, dirs, fs in os.walk(p):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for f in sorted(fs):
                yield os.path.join(root, f)


def read_text(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def scrub_text(text, pats):
    found = []
    for label, rx, repl in pats:
        def sub(m, label=label, repl=repl):
            r = repl(m) if callable(repl) else m.expand(repl)
            if r is None:
                return m.group(0)
            found.append((label, m.group(0)))
            return r
        text = rx.sub(sub, text)
    return text, found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--write", action="store_true", help="redact the files in place")
    ap.add_argument("--name", action="append", default=[], help="extra string to redact (repeatable)")
    ap.add_argument("--allow-binary", action="store_true", help="do not count non-text files as findings")
    a = ap.parse_args(argv)
    for n in a.name:
        if len(n.strip()) < 4 or n.strip().lower() in GENERIC_NAMES:
            print(f"--name {n!r} is too generic: it would also erase model names such as iPad16,3. "
                  "Pass the full device name, e.g. \"Ana's iPad\".", file=sys.stderr)
            return 2
    pats = patterns(a.name)
    remaining, binary = 0, []
    for f in files(a.paths):
        text = read_text(f)
        if text is None:
            binary.append(f)
            continue
        new, found = scrub_text(text, pats)
        if not found:
            continue
        kinds = sorted({k for k, _ in found})
        sample = sorted({v for _, v in found})[:3]
        print(f"{f}: {len(found)} hit(s) [{', '.join(kinds)}] e.g. {sample}")
        if a.write:
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(new)
        else:
            remaining += len(found)
    for f in binary:
        print(f"not text, cannot be checked automatically{' (allowed)' if a.allow_binary else ''}: {f}")
    if not a.allow_binary:
        remaining += len(binary)
    if remaining:
        print(f"{remaining} finding(s) left. Redact with --write; check non-text files by hand, "
              "then pass --allow-binary.")
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main())

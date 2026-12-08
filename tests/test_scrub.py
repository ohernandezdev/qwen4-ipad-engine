import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import scrub  # noqa: E402

# Every identifier below is synthetic.
SECRETS = {
    "udid": '"udid": "00008132-0123456789ABCDEF"',
    "udid_nodash": "device 000081320123456789ABCDEF attached",
    "home": '"path": "/home/ana/models/x.gguf"',
    "win_home": '"p": "C:\\\\Users\\\\ana\\\\models"',
    "mac": '"mac": "aa:bb:cc:dd:ee:ff", "mac2": "AA-BB-CC-DD-EE-01"',
    "ipv4": '"ip": "192.168.1.20"',
    "ipv6": '"ip6": "fe80::1c2b:3a4d:5e6f:7a8b"',
    "email": '"who": "ana@example.com"',
    "serial": '"SerialNumber": "F9XYZ12345", Serial Number: G7ABC98765',
    "ecid": "ECID 0x1A2B3C4D5E6F7",
    "chip": '"UniqueChipID": 7364527364527364',
    "host": '"hostname": "anas-mbp", "host": "anas-mbp.local"',
    "ssid": '"SSID": "Casa Ana 5G"',
    "token": "Authorization: Bearer abcdefghijklmnopqrstuvwx and hf_ABCDEFGHIJKLMNOPQRSTUVWX",
    "container": "/private/var/mobile/Containers/Data/Application/0A1B2C3D-0A1B-0A1B-0A1B-0A1B2C3D4E5F/Documents",
    "name_typographic": '"name": "Ana\u2019s iPad"',
    "name_escaped": '"name": "Ana\\u2019s iPad"',
}
LEAKS = ["0123456789ABCDEF", "/home/ana", "\\\\Users\\\\ana", "aa:bb:cc", "AA-BB-CC", "192.168.1.20",
         "fe80::1c2b", "ana@example.com", "F9XYZ12345", "G7ABC98765", "0x1A2B3C4D5E6F7", "7364527364527364",
         "anas-mbp", "Casa Ana", "abcdefghijklmnopqrstuvwx", "hf_ABCDEFGH", "0A1B2C3D-0A1B", "Ana\u2019s",
         "Ana\\u2019s"]
KEEP = {
    "loopback": '"lo": "127.0.0.1", "lo6": "::1"',
    "hf_rev": '"rev": "252c8a4e0123456789abcdef0123456789abcdef"',
    "metrics": '"decode_tok_s": 12.65, "ms_per_token": 79.0, "time": "12:30:45"',
    "versions": '"version": "1.2.3.4", "build 10.0.0.1", "v2.0.1.7"',
    "model": '"hw.machine": "iPad16,3"',
    "serial_word": '"serial": "dispatch"',
    "prose": "the hostname is set by iPadOS",
    "docs": "/Documents/qbench",
}


class ScrubTest(unittest.TestCase):
    def test_redacts_personal_data(self):
        text = "\n".join(SECRETS.values())
        out, found = scrub.scrub_text(text, scrub.patterns(["Ana's iPad"]))
        for leak in LEAKS:
            self.assertNotIn(leak, out, f"leaked {leak!r}:\n{out}")

    def test_keeps_measurements_and_hashes(self):
        text = "\n".join(KEEP.values())
        out, found = scrub.scrub_text(text, scrub.patterns(["Ana's iPad"]))
        self.assertEqual(out, text, f"changed: {found}")

    def test_generic_name_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(scrub.main([d, "--name", "iPad"]), 2)

    def test_binary_files_count_until_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "shot.png"), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n\x00\x00")
            self.assertEqual(scrub.main([d]), 1)
            self.assertEqual(scrub.main([d, "--allow-binary"]), 0)

    def test_write_then_clean_exit_status(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "result.json")
            with open(p, "w") as f:
                f.write("\n".join(SECRETS.values()) + "\n" + "\n".join(KEEP.values()))
            self.assertEqual(scrub.main([d, "--name", "Ana's iPad"]), 1)
            self.assertEqual(scrub.main([d, "--name", "Ana's iPad", "--write"]), 0)
            self.assertEqual(scrub.main([d, "--name", "Ana's iPad"]), 0)
            with open(p) as f:
                out = f.read()
            for kept in KEEP.values():
                self.assertIn(kept, out)


if __name__ == "__main__":
    unittest.main()

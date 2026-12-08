import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import scrub  # noqa: E402

SAMPLE = ('{"udid": "00008132-0123456789ABCDEF", "path": "/home/ana/models/x.gguf", '
          '"mac": "aa:bb:cc:dd:ee:ff", "ip": "192.168.1.20", "lo": "127.0.0.1", '
          '"who": "ana@example.com", "dev": "Ana iPad", "SerialNumber": "F9XYZ12345", '
          '"rev": "252c8a4e0123456789abcdef0123456789abcdef", "decode_tok_s": 12.65, '
          '"container": "/private/var/mobile/Containers/Data/Application/'
          '0A1B2C3D-0A1B-0A1B-0A1B-0A1B2C3D4E5F/Documents/qbench"}\n')


class ScrubTest(unittest.TestCase):
    def test_redacts_personal_data_and_keeps_measurements(self):
        out, found = scrub.scrub_text(SAMPLE, scrub.patterns(["Ana iPad"]))
        for secret in ("00008132-0123456789ABCDEF", "/home/ana", "aa:bb:cc:dd:ee:ff", "192.168.1.20",
                       "ana@example.com", "Ana iPad", "F9XYZ12345", "0A1B2C3D-0A1B"):
            self.assertNotIn(secret, out)
        for kept in ("127.0.0.1", "252c8a4e0123456789abcdef0123456789abcdef", "12.65", "/Documents/qbench"):
            self.assertIn(kept, out)
        self.assertEqual(len({k for k, _ in found}), 7)

    def test_write_then_clean_exit_status(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "result.json")
            with open(p, "w") as f:
                f.write(SAMPLE)
            self.assertEqual(scrub.main([d, "--name", "Ana iPad"]), 1)
            self.assertEqual(scrub.main([d, "--name", "Ana iPad", "--write"]), 0)
            self.assertEqual(scrub.main([d, "--name", "Ana iPad"]), 0)


if __name__ == "__main__":
    unittest.main()

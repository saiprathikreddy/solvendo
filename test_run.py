"""Exercise the actual entry point with a fresh offline Linux virtualenv."""
import csv
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
import venv


ROOT = Path(__file__).resolve().parent
FIELDS = ("record_id", "name", "jurisdiction", "city", "address_line", "incorporated",
          "registry_ref")


def write_register(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        writer.writerows(rows)


class RunScriptTest(unittest.TestCase):
    def test_headerless_deterministic_inference_in_clean_venv(self):
        with tempfile.TemporaryDirectory(prefix="solvendo test ") as directory:
            work = Path(directory)
            environment = work / "venv"
            venv.EnvBuilder(with_pip=True).create(environment)
            python = environment / "bin" / "python"
            subprocess.run([
                python, "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                "--no-index", "--find-links", ROOT / "vendor", "-r", ROOT / "requirements.txt",
            ], cwd=work, check=True)
            subprocess.run([python, "-m", "pip", "check"], cwd=work, check=True)

            a_path, b_path = work / "register a.csv", work / "register b.csv"
            write_register(a_path, [
                ("A000009", "Méridian Valve Technologies GmbH", "DE", "München",
                 "18 Zoll Road, München", "05-07-2004", "AB123"),
                ("A000007", "Amber Crane Holdings Limited", "GB", "London",
                 "12 King Road, London", "2011", ""),
            ])
            write_register(b_path, [
                ("B000003", "Meridian Valve Technologies GmbH", "US", "Denver",
                 "40 Broadway, Denver", "2018-01-02", ""),
                ("B000002", "Meridian Valve Technologies GmbH", "DE", "Munchen",
                 "18 Zoll Road, Munchen", "2004", ""),
                ("B000001", "MERIDIAN VALVE TECH. G.M.B.H.", "DE", "Munchen",
                 "18 Zoll Rd., München", "07/05/2004", "XY111"),
                ("B000004", "Orchid Milling Ltd", "GB", "Cardiff", "", "2006", ""),
            ])

            run = ROOT / "run.sh"
            self.assertTrue(run.stat().st_mode & stat.S_IXUSR, "run.sh must be executable")
            output = work / "matches out.csv"
            command = [run, a_path, b_path, output]
            env = os.environ | {"PYTHON": str(python)}
            expected = b"A000009,B000001\nA000009,B000002\n"
            for _ in range(2):
                result = subprocess.run(command, cwd=work, env=env, capture_output=True,
                                        text=True, check=True, timeout=90)
                self.assertEqual(output.read_bytes(), expected)
                self.assertEqual(json.loads(result.stderr)["matches"], 2)


if __name__ == "__main__":
    unittest.main()

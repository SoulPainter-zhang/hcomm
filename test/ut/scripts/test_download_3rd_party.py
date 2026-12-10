# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "download_3rd_party.sh"
BASH = "bash"
if os.name == "nt":
    git_exec_path = Path(subprocess.check_output(["git", "--exec-path"], text=True).strip())
    BASH = str(git_exec_path.parents[2] / "bin" / "bash.exe")


def shell_path(path):
    path = Path(path)
    if os.name != "nt" or not path.drive:
        return str(path)
    return f"/{path.drive[0].lower()}{path.as_posix()[2:]}"


class DownloadThirdPartyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache with spaces"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.download_log = self.root / "downloads.log"
        self.expected_hashes = {
            "abseil-cpp-20230802.1.tar.gz": "987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed",
            "backport-CVE-2025-0838.patch": "a4e4ef6fc4f4c1ed871a3472c5e650068aaadaad2adfef2c8ccb00918bb36d8c",
            "boost_1_87_0.tar.gz": "f55c340aa49763b1925ccf02b2e83f35fdcf634c9d5164a2acb87540173c741d",
            "cmake-9.2.0-001.tar.gz": "d0709c53d6c89259a2cd229842c8ab92f5f39315d0ae1a1f53ef1a8b58bdb73f",
            "googletest-1.14.0.tar.gz": "8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7",
            "json-3.12.0.tar.gz": "4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187",
            "makeself-release-2.5.0.tar.gz": "705d0376db9109a8ef1d4f3876c9997ee6bed454a23619e1dbc03d25033e46ea",
            "makeself-2.5.0.patch": "abb9efe26f95db61ce927a7d046ea2c73ec908cec984ea6316892b4c8b11d784",
            "mockcpp-2.7.tar.gz": "73ab0a8b6d1052361c2cebd85e022c0396f928d2e077bf132790ae3be766f603",
            "openssl-openssl-3.0.9.tar.gz": "2eec31f2ac0e126ff68d8107891ef534159c4fcfb095365d4cd4dc57d82616ee",
            "protobuf-25.1.tar.gz": "9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42",
            "rdma-core-42.7.tar.gz": "aa935de1fcd07c42f7237b0284b5697b1ace2a64f2bcfca3893185bc91b8c74d",
            "rdma-core-42.7.patch": "54ca56b3b68bc465a78dd5839cd7110610745c7152a1dc3a72b265deeebb905f",
            "cann-hcomm-utils_9.2.0_linux-x86_64.tar.gz":
                "f2c6f5e8f4ba3561e39625f0773abb98b94923e31a7c20010959566aaacc29df",
            "cann-hcomm-utils_9.2.0_linux-aarch64.tar.gz":
                "f33f9bc5b6f6e2c74c8ac461a1f0e368219500ab9361cf63b73d1ac99567b3f3",
        }
        self.write_executable("uname", "#!/usr/bin/env bash\nprintf '%s\\n' \"${FAKE_ARCH:-x86_64}\"\n")
        self.write_executable("curl", "#!/usr/bin/env bash\nexec \"${TEST_PYTHON}\" \"${FAKE_BIN}/curl.py\" \"$@\"\n")
        self.write_executable("curl.py", """import os
from pathlib import Path
import sys
args = sys.argv[1:]
output = Path(args[args.index("--output") + 1])
url = args[-1]
name = output.name[:-5] if output.name.endswith(".part") else output.name
with open(os.environ["DOWNLOAD_LOG"], "a", encoding="utf-8") as log:
    log.write(url + "\\n")
if os.environ.get("EMPTY_DOWNLOAD") == name:
    output.write_bytes(b"")
else:
    output.write_bytes(("valid:" + name).encode())
""")
        hash_lines = ["expected = {"]
        hash_lines.extend(f"    {name!r}: {digest!r}," for name, digest in self.expected_hashes.items())
        hash_lines.append("}")
        self.write_executable("sha256sum", "#!/usr/bin/env bash\nexec \"${TEST_PYTHON}\" \"${FAKE_BIN}/sha256sum.py\" \"$@\"\n")
        self.write_executable("sha256sum.py", """import hashlib
from pathlib import Path
import sys
""" + "\n".join(hash_lines) + """
for item in sys.argv[1:]:
    path = Path(item)
    name = path.name[:-5] if path.name.endswith(".part") else path.name
    content = path.read_bytes()
    digest = expected.get(name) if content == b"valid:" + name.encode() else None
    print((digest or hashlib.sha256(content).hexdigest()) + "  " + item)
""")

    def tearDown(self):
        self.temp.cleanup()

    def write_executable(self, name, content):
        path = self.bin / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def run_script(self, *args, arch="x86_64", empty_download=None, cwd=None, script=SCRIPT):
        env = dict(os.environ)
        env.update({
            "DOWNLOAD_LOG": shell_path(self.download_log),
            "FAKE_ARCH": arch,
            "FAKE_BIN": shell_path(self.bin),
            "TEST_PYTHON": shell_path(sys.executable),
        })
        if empty_download:
            env["EMPTY_DOWNLOAD"] = empty_download
        return subprocess.run(
            [BASH, "-c", 'export PATH="$1:$PATH"; shift; exec bash "$@"',
             "download-test", shell_path(self.bin), shell_path(script), *args],
            text=True, capture_output=True, env=env, cwd=cwd)

    def downloads(self):
        if not self.download_log.exists():
            return []
        return self.download_log.read_text(encoding="utf-8").splitlines()

    def test_prepare_product_and_test_dependencies_and_reuse_cache(self):
        result = self.run_script("--3rd_party", shell_path(self.cache))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.downloads()), 14)
        for name in self.expected_hashes:
            if "hcomm-utils" in name and "x86_64" not in name:
                continue
            subdirectory = "pkg" if name in {
                "backport-CVE-2025-0838.patch", "makeself-2.5.0.patch", "rdma-core-42.7.patch",
                "cann-hcomm-utils_9.2.0_linux-x86_64.tar.gz",
            } else ""
            self.assertTrue((self.cache / subdirectory / name).is_file(), name)
        self.assertEqual(
            (self.cache / "mockcpp-2.7_py3.patch").read_bytes(),
            (ROOT / "third_party" / "mockcpp-2.7_py3.patch").read_bytes())
        result = self.run_script(f"--3rd_party={shell_path(self.cache)}")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.downloads()), 14)

    def test_corrupt_cache_is_downloaded_again(self):
        corrupt = self.cache / "json-3.12.0.tar.gz"
        corrupt.parent.mkdir(parents=True)
        corrupt.write_bytes(b"corrupt")
        result = self.run_script("--3rd_party", shell_path(self.cache))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(corrupt.read_bytes(), b"valid:json-3.12.0.tar.gz")
        self.assertEqual(len(self.downloads()), 14)

    def test_empty_download_is_rejected_without_partial_files(self):
        result = self.run_script(
            "--3rd_party", shell_path(self.cache), empty_download="json-3.12.0.tar.gz")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("empty", result.stderr)
        self.assertFalse((self.cache / "json-3.12.0.tar.gz").exists())
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_relative_cache_path_does_not_copy_patch_onto_itself(self):
        repo = self.root / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "third_party").mkdir()
        shutil.copy2(SCRIPT, repo / "scripts" / SCRIPT.name)
        shutil.copy2(
            ROOT / "third_party" / "mockcpp-2.7_py3.patch", repo / "third_party" / "mockcpp-2.7_py3.patch")
        result = self.run_script(
            "--3rd_party", "third_party", cwd=repo, script=repo / "scripts" / SCRIPT.name)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            (repo / "third_party" / "mockcpp-2.7_py3.patch").read_bytes(),
            (ROOT / "third_party" / "mockcpp-2.7_py3.patch").read_bytes())

    def test_unknown_architecture_fails_before_downloading(self):
        result = self.run_script("--3rd_party", shell_path(self.cache), arch="armv7l")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unsupported architecture", result.stderr)
        self.assertEqual(self.downloads(), [])

    def test_mockcpp_patch_has_pinned_official_hash(self):
        patch = ROOT / "third_party" / "mockcpp-2.7_py3.patch"
        self.assertEqual(
            hashlib.sha256(patch.read_bytes()).hexdigest(),
            "600c0a263182b1f988e77bb907666d24a72d6ea624a52212d61750384745327d")


if __name__ == "__main__":
    unittest.main()

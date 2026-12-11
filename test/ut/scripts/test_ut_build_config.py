# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# CANN Open Software License Agreement Version 2.0.

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[3]


class UtBuildConfigTest(unittest.TestCase):
    def test_aarch64_monolithic_ut_uses_large_code_model(self):
        root_cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        legacy_ut_cmake = (ROOT / "test" / "legacy" / "ut" / "CMakeLists.txt").read_text(encoding="utf-8")
        mockcpp_cmake = (ROOT / "cmake" / "third_party" / "mockcpp.cmake").read_text(encoding="utf-8")
        self.assertIn("include(cmake/third_party/gtest.cmake)", root_cmake)
        gtest_path = ROOT / "cmake" / "third_party" / "gtest.cmake"
        self.assertTrue(gtest_path.is_file(), "HCOMM must pin the gtest build configuration")
        gtest_cmake = gtest_path.read_text(encoding="utf-8")
        for config in (legacy_ut_cmake, mockcpp_cmake, gtest_cmake):
            self.assertIn("if(HCOMM_AARCH64_LARGE_UT)", config)
            self.assertIn("-mcmodel=large", config)
        self.assertIn("target_link_options(hccl_v2_utest PRIVATE -mcmodel=large)", legacy_ut_cmake)
        self.assertIn("add_test(NAME hccl_ut_build_config", legacy_ut_cmake)
        self.assertIn('if(ENABLE_UT AND TARGET_ARCH STREQUAL "aarch64")', root_cmake)

    def test_large_ut_third_party_libraries_do_not_reuse_small_model_cache(self):
        mockcpp_cmake = (ROOT / "cmake" / "third_party" / "mockcpp.cmake").read_text(encoding="utf-8")
        gtest_cmake = (ROOT / "cmake" / "third_party" / "gtest.cmake").read_text(encoding="utf-8")
        self.assertIn("mockcpp_ut_aarch64_large", mockcpp_cmake)
        self.assertIn("gtest_ut_aarch64_large", gtest_cmake)


if __name__ == "__main__":
    unittest.main()

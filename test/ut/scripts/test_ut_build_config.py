# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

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
        self.assertIn("target_link_options(hccl_v2_utest PRIVATE -mcmodel=large -no-pie)", legacy_ut_cmake)
        self.assertIn("target_compile_options(hccl_v2_utest PRIVATE -mcmodel=large -fno-PIC -fno-PIE)", legacy_ut_cmake)
        for config in (mockcpp_cmake, gtest_cmake):
            self.assertIn("-fno-PIC -fno-PIE", config)
        self.assertIn("add_test(NAME hccl_ut_build_config", legacy_ut_cmake)
        self.assertIn('if(ENABLE_UT AND TARGET_ARCH STREQUAL "aarch64")', root_cmake)

    def test_large_ut_pic_flags_are_target_specific_and_ibverbs_is_linked(self):
        interface_cmake = (ROOT / "cmake" / "intf_pub_gccnative.cmake").read_text(encoding="utf-8")
        self.assertNotIn("-fPIC", interface_cmake)
        self.assertIn("ibverbs", interface_cmake)
        self.assertNotIn("-libverbs", interface_cmake)
        legacy_ut_cmake = (ROOT / "test" / "legacy" / "ut" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("target_compile_options(hccl_v2_utest PRIVATE -mcmodel=large -fno-PIC -fno-PIE)", legacy_ut_cmake)
        self.assertIn("target_link_options(hccl_v2_utest PRIVATE -mcmodel=large -no-pie)", legacy_ut_cmake)

    def test_large_ut_patches_mockcpp_pic_flag(self):
        mockcpp_cmake = (ROOT / "cmake" / "third_party" / "mockcpp.cmake").read_text(encoding="utf-8")
        patch_path = ROOT / "third_party" / "mockcpp-2.7_no_pic.patch"
        self.assertIn("mockcpp-2.7_no_pic.patch", mockcpp_cmake)
        self.assertIn("patch -p1 < ${MOCKCPP_NO_PIC_PATCH_PATH}", mockcpp_cmake)
        self.assertNotIn("--binary", mockcpp_cmake)
        self.assertIn("if(HCOMM_AARCH64_LARGE_UT)", mockcpp_cmake)
        patch = patch_path.read_text(encoding="utf-8")
        self.assertIn("-  add_definitions(-fPIC)", patch)
        self.assertIn("+  add_definitions(-fno-PIC -fno-PIE)", patch)

    def test_st_reuses_root_gtest_configuration(self):
        st_cmake = (ROOT / "test" / "legacy" / "st" / "algorithm" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("include(${HCOMM_ROOT_PATH}/cmake/third_party/gtest.cmake)", st_cmake)
        self.assertNotIn("add_cann_third_party(gtest)", st_cmake)

    def test_mockcpp_source_is_normalized_before_no_pic_patch(self):
        mockcpp_cmake = (ROOT / "cmake" / "third_party" / "mockcpp.cmake").read_text(encoding="utf-8")
        normalize = "COMMAND sed -i s/\\r$// <SOURCE_DIR>/CMakeLists.txt <SOURCE_DIR>/src/CMakeLists.txt"
        self.assertIn(normalize, mockcpp_cmake)
        self.assertLess(mockcpp_cmake.index("${MOCKCPP_PATCH_PATH}"), mockcpp_cmake.index(normalize))
        self.assertLess(mockcpp_cmake.index(normalize), mockcpp_cmake.index("${MOCKCPP_NO_PIC_PATCH_COMMAND}"))
        attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
        self.assertNotIn("/third_party/mockcpp-2.7_no_pic.patch -text", attributes)
        patch_bytes = (ROOT / "third_party" / "mockcpp-2.7_no_pic.patch").read_bytes()
        self.assertNotIn(b"\r\n", patch_bytes)

    def test_large_ut_third_party_libraries_do_not_reuse_small_model_cache(self):
        mockcpp_cmake = (ROOT / "cmake" / "third_party" / "mockcpp.cmake").read_text(encoding="utf-8")
        gtest_cmake = (ROOT / "cmake" / "third_party" / "gtest.cmake").read_text(encoding="utf-8")
        self.assertIn("mockcpp_ut_aarch64_large", mockcpp_cmake)
        self.assertIn("gtest_ut_aarch64_large", gtest_cmake)


if __name__ == "__main__":
    unittest.main()

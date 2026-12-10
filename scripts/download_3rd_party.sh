#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
THIRD_PARTY_PATH="${REPO_ROOT}/third_party"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --3rd_party)
            [[ $# -ge 2 ]] || { echo "--3rd_party requires a directory" >&2; exit 2; }
            THIRD_PARTY_PATH=$2
            shift 2
            ;;
        --3rd_party=*)
            THIRD_PARTY_PATH=${1#*=}
            shift
            ;;
        -h|--help)
            echo "usage: $0 [--3rd_party <directory>]"
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            echo "usage: $0 [--3rd_party <directory>]" >&2
            exit 2
            ;;
    esac
done
[[ -n ${THIRD_PARTY_PATH} ]] || { echo "third-party directory must not be empty" >&2; exit 2; }
for tool in curl sha256sum uname; do
    command -v "${tool}" >/dev/null || { echo "missing required tool: ${tool}" >&2; exit 2; }
done

case "$(uname -m)" in
    x86_64|amd64|AMD64) ARCH=x86_64 ;;
    aarch64|arm64|ARM64) ARCH=aarch64 ;;
    *)
        echo "unsupported architecture: $(uname -m); expected x86_64 or aarch64" >&2
        exit 2
        ;;
esac

verify_file() {
    local path=$1 expected=$2 actual
    [[ -s ${path} ]] || return 1
    actual=$(sha256sum "${path}") || return 1
    [[ ${actual%% *} == "${expected}" ]]
}

download_file() {
    local relative_path=$1 url=$2 expected=$3
    local destination="${THIRD_PARTY_PATH}/${relative_path}"
    local partial="${destination}.part"
    local actual
    mkdir -p "$(dirname "${destination}")"
    if verify_file "${destination}" "${expected}"; then
        printf '[ThirdParty] verified cache: %s\n' "${relative_path}"
        return 0
    fi
    if [[ -e ${destination} ]]; then
        printf '[ThirdParty] replacing empty or invalid cache: %s\n' "${relative_path}" >&2
        rm -f "${destination}"
    fi
    rm -f "${partial}"
    printf '[ThirdParty] downloading: %s\n' "${url}"
    if ! curl --fail --location --connect-timeout 30 --retry 3 --output "${partial}" "${url}"; then
        rm -f "${partial}"
        echo "failed to download ${url}" >&2
        return 1
    fi
    if [[ ! -s ${partial} ]]; then
        rm -f "${partial}"
        echo "downloaded file is empty: ${url}" >&2
        return 1
    fi
    if ! verify_file "${partial}" "${expected}"; then
        actual=$(sha256sum "${partial}")
        rm -f "${partial}"
        echo "SHA256 mismatch for ${relative_path}: expected ${expected}, actual ${actual%% *}" >&2
        return 1
    fi
    mv "${partial}" "${destination}"
}

OBS_BASE=https://cann-3rd.obs.cn-north-4.myhuaweicloud.com
HCOMM_UTILS_BASE=https://ascend-cann.obs.cn-north-4.myhuaweicloud.com/CANN/20260729_newest

MOCKCPP_PATCH=mockcpp-2.7_py3.patch
MOCKCPP_PATCH_SHA256=600c0a263182b1f988e77bb907666d24a72d6ea624a52212d61750384745327d
if ! verify_file "${REPO_ROOT}/third_party/${MOCKCPP_PATCH}" "${MOCKCPP_PATCH_SHA256}"; then
    echo "missing or invalid pinned patch: ${REPO_ROOT}/third_party/${MOCKCPP_PATCH}" >&2
    exit 1
fi
mkdir -p "${THIRD_PARTY_PATH}"
if [[ ! -e "${THIRD_PARTY_PATH}/${MOCKCPP_PATCH}" \
    || ! ${REPO_ROOT}/third_party/${MOCKCPP_PATCH} -ef "${THIRD_PARTY_PATH}/${MOCKCPP_PATCH}" ]]; then
    cp "${REPO_ROOT}/third_party/${MOCKCPP_PATCH}" "${THIRD_PARTY_PATH}/${MOCKCPP_PATCH}"
fi
verify_file "${THIRD_PARTY_PATH}/${MOCKCPP_PATCH}" "${MOCKCPP_PATCH_SHA256}" || {
    echo "failed to verify cached ${MOCKCPP_PATCH}" >&2
    exit 1
}

download_file abseil-cpp-20230802.1.tar.gz \
    "${OBS_BASE}/abseil-cpp/abseil-cpp-20230802.1.tar.gz" \
    987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed
download_file pkg/backport-CVE-2025-0838.patch \
    "https://gitcode.com/cann-src-third-party/abseil-cpp/releases/download/20230802.1-h0/backport-CVE-2025-0838.patch" \
    a4e4ef6fc4f4c1ed871a3472c5e650068aaadaad2adfef2c8ccb00918bb36d8c
download_file boost_1_87_0.tar.gz "${OBS_BASE}/boost/boost_1_87_0.tar.gz" \
    f55c340aa49763b1925ccf02b2e83f35fdcf634c9d5164a2acb87540173c741d
download_file cmake-9.2.0-001.tar.gz \
    "https://raw.gitcode.com/cann/cmake/archive/refs/heads/9.2.0-001.tar.gz" \
    d0709c53d6c89259a2cd229842c8ab92f5f39315d0ae1a1f53ef1a8b58bdb73f
download_file googletest-1.14.0.tar.gz "${OBS_BASE}/googletest/googletest-1.14.0.tar.gz" \
    8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7
download_file json-3.12.0.tar.gz "${OBS_BASE}/json/json-3.12.0.tar.gz" \
    4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187
download_file makeself-release-2.5.0.tar.gz "${OBS_BASE}/makeself/makeself-release-2.5.0.tar.gz" \
    705d0376db9109a8ef1d4f3876c9997ee6bed454a23619e1dbc03d25033e46ea
download_file pkg/makeself-2.5.0.patch "${OBS_BASE}/makeself/makeself-2.5.0.patch" \
    abb9efe26f95db61ce927a7d046ea2c73ec908cec984ea6316892b4c8b11d784
download_file mockcpp-2.7.tar.gz "${OBS_BASE}/mockcpp/mockcpp-2.7.tar.gz" \
    73ab0a8b6d1052361c2cebd85e022c0396f928d2e077bf132790ae3be766f603
download_file openssl-openssl-3.0.9.tar.gz "${OBS_BASE}/openssl/openssl-openssl-3.0.9.tar.gz" \
    2eec31f2ac0e126ff68d8107891ef534159c4fcfb095365d4cd4dc57d82616ee
download_file protobuf-25.1.tar.gz "${OBS_BASE}/protobuf/protobuf-25.1.tar.gz" \
    9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42
download_file rdma-core-42.7.tar.gz "${OBS_BASE}/rdma-core/rdma-core-42.7.tar.gz" \
    aa935de1fcd07c42f7237b0284b5697b1ace2a64f2bcfca3893185bc91b8c74d
download_file pkg/rdma-core-42.7.patch "${OBS_BASE}/rdma-core/rdma-core-42.7.patch" \
    54ca56b3b68bc465a78dd5839cd7110610745c7152a1dc3a72b265deeebb905f
if [[ ${ARCH} == aarch64 ]]; then
    HCOMM_UTILS_SHA256=f33f9bc5b6f6e2c74c8ac461a1f0e368219500ab9361cf63b73d1ac99567b3f3
else
    HCOMM_UTILS_SHA256=f2c6f5e8f4ba3561e39625f0773abb98b94923e31a7c20010959566aaacc29df
fi
HCOMM_UTILS_FILE="cann-hcomm-utils_9.2.0_linux-${ARCH}.tar.gz"
download_file "pkg/${HCOMM_UTILS_FILE}" "${HCOMM_UTILS_BASE}/${HCOMM_UTILS_FILE}" "${HCOMM_UTILS_SHA256}"

printf '[ThirdParty] product and UT/ST dependency cache is ready: %s\n' "${THIRD_PARTY_PATH}"

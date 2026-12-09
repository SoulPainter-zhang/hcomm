/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HYBRID_ROCE_EXCHANGE_H
#define HYBRID_ROCE_EXCHANGE_H

#include <cstdint>
#include <vector>
#include "hccl_common.h"
#include "private_types.h"
#include "exchange_data_format.h"
#include "transport_pub.h"

namespace hcomm {

constexpr uint32_t HYBRID_EXCHANGE_MAGIC = 0x484C5831U;
constexpr uint16_t HYBRID_EXCHANGE_VERSION = 3U;

struct HybridExchangeHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t headerSize;
    uint32_t bodySize;
    uint32_t reserved;
};

constexpr uint64_t HYBRID_COMPLETION_SIZE = 8U;
constexpr size_t HYBRID_MEM_WIRE_SIZE = 48U;
constexpr size_t HYBRID_EXCHANGE_BODY_SIZE
    = sizeof(uint32_t) + 2U * HYBRID_MEM_WIRE_SIZE + sizeof(uint8_t) + 2U * sizeof(uint32_t)
      + 2U * HYBRID_MEM_WIRE_SIZE;

bool IsMemoryRangeInside(uint64_t addr, uint64_t len, uint64_t base, uint64_t size);
HcclResult ClassifyHybridMemoryPair(const hccl::MemMsg& first, const hccl::MemMsg& second,
    hccl::MemMsg& payload, hccl::MemMsg& completion);
bool ParseHybridExchangeHeader(const uint8_t* data, size_t len);
HcclResult BuildHybridExchange(
    uint32_t qpNum, const hccl::MemMsg& dataNotify, const hccl::MemMsg& notifySrc, uint8_t atomicWrite,
    const RoceMemDetails& payload, const RoceMemDetails& completion, std::vector<uint8_t>& out);
HcclResult ParseHybridExchange(
    const uint8_t* data, size_t len, hccl::MemMsg& dataNotify, hccl::MemMsg& notifySrc, uint8_t& atomicWrite,
    hccl::MemMsg& payload, hccl::MemMsg& completion);

} // namespace hcomm

#endif // HYBRID_ROCE_EXCHANGE_H

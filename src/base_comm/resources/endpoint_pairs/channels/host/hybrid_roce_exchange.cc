/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hybrid_roce_exchange.h"

#include <limits>
#include <securec.h>

namespace hcomm {
namespace {
template <typename T>
HcclResult Append(const T& value, std::vector<uint8_t>& out)
{
    const size_t oldSize = out.size();
    out.resize(oldSize + sizeof(T));
    CHK_SAFETY_FUNC_RET(memcpy_s(out.data() + oldSize, sizeof(T), &value, sizeof(T)));
    return HCCL_SUCCESS;
}

template <typename T>
HcclResult Consume(const uint8_t*& cursor, size_t& remaining, T& value)
{
    CHK_PRT_RET(remaining < sizeof(T), HCCL_ERROR("[HybridExchange] truncated field"), HCCL_E_PARA);
    CHK_SAFETY_FUNC_RET(memcpy_s(&value, sizeof(T), cursor, sizeof(T)));
    cursor += sizeof(T);
    remaining -= sizeof(T);
    return HCCL_SUCCESS;
}

HcclResult AppendMemMsg(const hccl::MemMsg& mem, std::vector<uint8_t>& out)
{
    const size_t oldSize = out.size();
    const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mem.addr));
    const uint32_t memType = static_cast<uint32_t>(mem.memType);
    const int32_t mrRegFlag = static_cast<int32_t>(mem.mrRegFlag);
    constexpr uint32_t reserved = 0U;
    CHK_RET(Append(addr, out));
    CHK_RET(Append(static_cast<uint64_t>(mem.len), out));
    CHK_RET(Append(memType, out));
    CHK_RET(Append(mrRegFlag, out));
    CHK_RET(Append(static_cast<uint64_t>(mem.offset), out));
    CHK_RET(Append(static_cast<uint32_t>(mem.rkey), out));
    CHK_RET(Append(static_cast<uint32_t>(mem.lkey), out));
    CHK_RET(Append(static_cast<uint32_t>(mem.notifyId), out));
    CHK_RET(Append(reserved, out));
    CHK_PRT_RET(out.size() - oldSize != HYBRID_MEM_WIRE_SIZE,
        HCCL_ERROR("[HybridExchange] memory descriptor size mismatch"), HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

HcclResult ConsumeMemMsg(const uint8_t*& cursor, size_t& remaining, hccl::MemMsg& mem)
{
    uint64_t addr = 0U;
    uint64_t len = 0U;
    uint32_t memType = 0U;
    int32_t mrRegFlag = 0;
    uint64_t offset = 0U;
    uint32_t rkey = 0U;
    uint32_t lkey = 0U;
    uint32_t notifyId = 0U;
    uint32_t reserved = 0U;
    CHK_RET(Consume(cursor, remaining, addr));
    CHK_RET(Consume(cursor, remaining, len));
    CHK_RET(Consume(cursor, remaining, memType));
    CHK_RET(Consume(cursor, remaining, mrRegFlag));
    CHK_RET(Consume(cursor, remaining, offset));
    CHK_RET(Consume(cursor, remaining, rkey));
    CHK_RET(Consume(cursor, remaining, lkey));
    CHK_RET(Consume(cursor, remaining, notifyId));
    CHK_RET(Consume(cursor, remaining, reserved));
    CHK_PRT_RET(reserved != 0U, HCCL_ERROR("[HybridExchange] nonzero reserved memory descriptor bits"),
        HCCL_E_PARA);
    CHK_PRT_RET(addr > std::numeric_limits<uintptr_t>::max(),
        HCCL_ERROR("[HybridExchange] memory address cannot fit in uintptr_t"), HCCL_E_PARA);
    hccl::MemMsg newMem{};
    newMem.addr = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
    newMem.len = len;
    newMem.memType = static_cast<hccl::MemType>(memType);
    newMem.mrRegFlag = mrRegFlag;
    newMem.offset = offset;
    newMem.rkey = rkey;
    newMem.lkey = lkey;
    newMem.notifyId = notifyId;
    mem = newMem;
    return HCCL_SUCCESS;
}

bool ValidMemory(const hccl::MemMsg& mem)
{
    const uint64_t addr = reinterpret_cast<uint64_t>(mem.addr);
    return mem.addr != nullptr && mem.len > 0U && IsMemoryRangeInside(addr, mem.len, addr, mem.len);
}

hccl::MemMsg ToMemMsg(const RoceMemDetails& mem, hccl::MemType memType)
{
    hccl::MemMsg msg{};
    msg.addr = reinterpret_cast<void*>(static_cast<uintptr_t>(mem.addr));
    msg.len = mem.size;
    msg.lkey = mem.key;
    msg.memType = memType;
    msg.notifyId = INVALID_DPU_NOTIFY_ID;
    msg.mrRegFlag = 0;
    return msg;
}

bool MemoryRangesOverlap(const hccl::MemMsg& first, const hccl::MemMsg& second)
{
    const uint64_t firstAddr = reinterpret_cast<uint64_t>(first.addr);
    const uint64_t secondAddr = reinterpret_cast<uint64_t>(second.addr);
    return (firstAddr <= secondAddr && IsMemoryRangeInside(secondAddr, 1U, firstAddr, first.len))
           || (secondAddr <= firstAddr && IsMemoryRangeInside(firstAddr, 1U, secondAddr, second.len));
}
} // namespace

bool IsMemoryRangeInside(uint64_t addr, uint64_t len, uint64_t base, uint64_t size)
{
    return len <= size && addr >= base && addr - base <= size - len;
}

HcclResult ClassifyHybridMemoryPair(const hccl::MemMsg& first, const hccl::MemMsg& second,
    hccl::MemMsg& payload, hccl::MemMsg& completion)
{
    CHK_PRT_RET(!ValidMemory(first) || !ValidMemory(second),
        HCCL_ERROR("[HybridExchange] registered MR has an empty address, zero length or address overflow"),
        HCCL_E_PARA);
    CHK_PRT_RET((first.len == HYBRID_COMPLETION_SIZE) == (second.len == HYBRID_COMPLETION_SIZE),
        HCCL_ERROR("[HybridExchange] exactly one 8-byte completion MR is required"), HCCL_E_PARA);
    CHK_PRT_RET(MemoryRangesOverlap(first, second),
        HCCL_ERROR("[HybridExchange] payload and completion MRs overlap"), HCCL_E_PARA);
    const hccl::MemMsg& newPayload = first.len == HYBRID_COMPLETION_SIZE ? second : first;
    const hccl::MemMsg& newCompletion = first.len == HYBRID_COMPLETION_SIZE ? first : second;
    payload = newPayload;
    completion = newCompletion;
    return HCCL_SUCCESS;
}

bool ParseHybridExchangeHeader(const uint8_t* data, size_t len)
{
    if (data == nullptr || len != sizeof(HybridExchangeHeader)) {
        return false;
    }
    HybridExchangeHeader header{};
    if (memcpy_s(&header, sizeof(header), data, len) != EOK) {
        return false;
    }
    return header.magic == HYBRID_EXCHANGE_MAGIC && header.version == HYBRID_EXCHANGE_VERSION
           && header.headerSize == sizeof(HybridExchangeHeader) && header.bodySize == HYBRID_EXCHANGE_BODY_SIZE
           && header.reserved == 0U;
}

HcclResult BuildHybridExchange(
    uint32_t qpNum, const hccl::MemMsg& dataNotify, const hccl::MemMsg& notifySrc, uint8_t atomicWrite,
    const RoceMemDetails& payload, const RoceMemDetails& completion, std::vector<uint8_t>& out)
{
    CHK_PRT_RET(qpNum != 1U, HCCL_ERROR("[HybridExchange] only one QP is supported"), HCCL_E_NOT_SUPPORT);
    hccl::MemMsg payloadMsg = ToMemMsg(payload, hccl::MemType::USER_INPUT_MEM);
    hccl::MemMsg completionMsg = ToMemMsg(completion, hccl::MemType::USER_OUTPUT_MEM);
    hccl::MemMsg classifiedPayload{};
    hccl::MemMsg classifiedCompletion{};
    CHK_RET(ClassifyHybridMemoryPair(payloadMsg, completionMsg, classifiedPayload, classifiedCompletion));
    hccl::MemMsg resolvedDataNotify = dataNotify;
    hccl::MemMsg resolvedNotifySrc = notifySrc;
    if (resolvedDataNotify.addr == nullptr) {
        resolvedDataNotify = classifiedCompletion;
        resolvedDataNotify.memType = hccl::MemType::DATA_NOTIFY_MEM;
    }
    if (resolvedNotifySrc.addr == nullptr) {
        resolvedNotifySrc = classifiedCompletion;
        resolvedNotifySrc.memType = hccl::MemType::NOTIFY_SRC_MEM;
    }
    CHK_PRT_RET(atomicWrite != 0U, HCCL_ERROR("[HybridExchange] atomic write is unsupported"), HCCL_E_NOT_SUPPORT);

    out.clear();
    out.reserve(HYBRID_EXCHANGE_BODY_SIZE);
    CHK_RET(Append(qpNum, out));
    CHK_RET(AppendMemMsg(resolvedDataNotify, out));
    CHK_RET(AppendMemMsg(resolvedNotifySrc, out));
    CHK_RET(Append(atomicWrite, out));
    constexpr uint32_t deviceMemCount = 2U;
    constexpr uint32_t hostMemCount = 0U;
    CHK_RET(Append(deviceMemCount, out));
    CHK_RET(AppendMemMsg(classifiedPayload, out));
    CHK_RET(AppendMemMsg(classifiedCompletion, out));
    CHK_RET(Append(hostMemCount, out));
    CHK_PRT_RET(out.size() != HYBRID_EXCHANGE_BODY_SIZE, HCCL_ERROR("[HybridExchange] size mismatch"), HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

HcclResult ParseHybridExchange(
    const uint8_t* data, size_t len, hccl::MemMsg& dataNotify, hccl::MemMsg& notifySrc, uint8_t& atomicWrite,
    hccl::MemMsg& payload, hccl::MemMsg& completion)
{
    CHK_PTR_NULL(data);
    CHK_PRT_RET(len != HYBRID_EXCHANGE_BODY_SIZE, HCCL_ERROR("[HybridExchange] body length[%zu] invalid", len),
        HCCL_E_PARA);
    const uint8_t* cursor = data;
    size_t remaining = len;
    uint32_t qpNum = 0U;
    uint32_t deviceMemCount = 0U;
    uint32_t hostMemCount = 0U;
    hccl::MemMsg newDataNotify{};
    hccl::MemMsg newNotifySrc{};
    hccl::MemMsg first{};
    hccl::MemMsg second{};
    uint8_t newAtomicWrite = 0U;
    CHK_RET(Consume(cursor, remaining, qpNum));
    CHK_PRT_RET(qpNum != 1U, HCCL_ERROR("[HybridExchange] unsupported qpNum[%u]", qpNum), HCCL_E_NOT_SUPPORT);
    CHK_RET(ConsumeMemMsg(cursor, remaining, newDataNotify));
    CHK_RET(ConsumeMemMsg(cursor, remaining, newNotifySrc));
    CHK_RET(Consume(cursor, remaining, newAtomicWrite));
    CHK_RET(Consume(cursor, remaining, deviceMemCount));
    CHK_PRT_RET(deviceMemCount != 2U, HCCL_ERROR("[HybridExchange] device MR count[%u] != 2", deviceMemCount),
        HCCL_E_PARA);
    CHK_RET(ConsumeMemMsg(cursor, remaining, first));
    CHK_RET(ConsumeMemMsg(cursor, remaining, second));
    CHK_RET(Consume(cursor, remaining, hostMemCount));
    CHK_PRT_RET(remaining != 0U || hostMemCount != 0U, HCCL_ERROR("[HybridExchange] invalid trailing data"),
        HCCL_E_PARA);
    CHK_PTR_NULL(newDataNotify.addr);
    CHK_PTR_NULL(newNotifySrc.addr);
    CHK_PRT_RET(newAtomicWrite != 0U, HCCL_ERROR("[HybridExchange] atomic write is unsupported"), HCCL_E_NOT_SUPPORT);
    hccl::MemMsg newPayload{};
    hccl::MemMsg newCompletion{};
    CHK_RET(ClassifyHybridMemoryPair(first, second, newPayload, newCompletion));
    newPayload.memType = hccl::MemType::USER_INPUT_MEM;
    newPayload.mrRegFlag = 0;
    newCompletion.memType = hccl::MemType::USER_OUTPUT_MEM;
    newCompletion.mrRegFlag = 0;
    dataNotify = newDataNotify;
    notifySrc = newNotifySrc;
    atomicWrite = newAtomicWrite;
    payload = newPayload;
    completion = newCompletion;
    return HCCL_SUCCESS;
}

} // namespace hcomm

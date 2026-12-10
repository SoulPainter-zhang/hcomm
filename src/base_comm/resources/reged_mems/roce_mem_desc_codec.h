/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ROCE_MEM_DESC_CODEC_H
#define ROCE_MEM_DESC_CODEC_H

#include <exception>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include "exchange_rdma_buffer_dto.h"
#include "log.h"
#include "reged_mem_mgr.h"
#include "remote_rdma_rma_buffer.h"

namespace hcomm {
constexpr size_t LEGACY_ROCE_RDMA_BLOB_SIZE
    = sizeof(uint8_t) + sizeof(void*) + sizeof(uint64_t) + sizeof(void*) + sizeof(hccl::RmaMemType) + sizeof(uint32_t);
constexpr size_t ROCE_DTO_FIXED_SIZE = 2U * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);

namespace internal {
template <typename T>
HcclResult ReadPod(const void* data, size_t offset, T& value)
{
    CHK_SAFETY_FUNC_RET(memcpy_s(&value, sizeof(value), static_cast<const char*>(data) + offset, sizeof(value)));
    return HCCL_SUCCESS;
}

inline bool IsHostRoceMemDesc(const void* memDesc, uint32_t descLen)
{
    constexpr size_t suffixSize = sizeof(EndpointDesc) + sizeof(uint64_t);
    if (memDesc == nullptr || descLen < ROCE_DTO_FIXED_SIZE + suffixSize || descLen > MAX_MEM_DESC_LEN) {
        return false;
    }
    EndpointDesc endpointDesc{};
    return ReadPod(memDesc, descLen - suffixSize, endpointDesc) == HCCL_SUCCESS
           && endpointDesc.loc.locType == ENDPOINT_LOC_TYPE_HOST;
}

inline HcclResult ValidateHostRoceMemDesc(const void* memDesc, uint32_t descLen)
{
    constexpr size_t suffixSize = sizeof(EndpointDesc) + sizeof(uint64_t);
    CHK_PRT_RET(descLen < ROCE_DTO_FIXED_SIZE + suffixSize,
        HCCL_ERROR("[RoceMemDescCodec] invalid host descriptor length[%u]", descLen), HCCL_E_PARA);
    uint64_t memInfoLen = 0;
    CHK_RET(ReadPod(memDesc, 2U * sizeof(uint64_t) + sizeof(uint32_t), memInfoLen));
    const size_t maxInfoLen = descLen - ROCE_DTO_FIXED_SIZE - suffixSize;
    CHK_PRT_RET(memInfoLen != maxInfoLen,
        HCCL_ERROR("[RoceMemDescCodec] invalid memInfoLen[%llu], descLen[%u]",
            static_cast<unsigned long long>(memInfoLen), descLen), HCCL_E_PARA);
    return HCCL_SUCCESS;
}

inline HcclResult EncodeLegacyRoceMemDesc(const Hccl::ExchangeRdmaBufferDto& dto, std::string& rdmaBlob)
{
    const uint8_t type = static_cast<uint8_t>(hccl::RmaType::RDMA_RMA);
    void* addr = reinterpret_cast<void*>(static_cast<uintptr_t>(dto.addr));
    const uint64_t size = dto.size;
    void* devAddr = addr;
    const hccl::RmaMemType memType = hccl::RmaMemType::DEVICE;
    const uint32_t lkey = dto.rkey;
    std::ostringstream stream;
    stream.write(reinterpret_cast<const char*>(&type), sizeof(type));
    stream.write(reinterpret_cast<const char*>(&addr), sizeof(addr));
    stream.write(reinterpret_cast<const char*>(&size), sizeof(size));
    stream.write(reinterpret_cast<const char*>(&devAddr), sizeof(devAddr));
    stream.write(reinterpret_cast<const char*>(&memType), sizeof(memType));
    stream.write(reinterpret_cast<const char*>(&lkey), sizeof(lkey));
    rdmaBlob = stream.str();
    CHK_PRT_RET(!stream.good() || rdmaBlob.size() != LEGACY_ROCE_RDMA_BLOB_SIZE,
        HCCL_ERROR("[RoceMemDescCodec] encode legacy descriptor failed"), HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

inline HcclResult ParseDeviceRoceMemDescImpl(
    const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc, std::string& rdmaBlob)
{
    CHK_PTR_NULL(memDesc);
    CHK_PRT_RET(descLen < sizeof(EndpointDesc) || descLen > MAX_MEM_DESC_LEN,
        HCCL_ERROR("[RoceMemDescCodec] invalid descriptor length[%u]", descLen), HCCL_E_PARA);
    if (IsHostRoceMemDesc(memDesc, descLen)) {
        CHK_RET(ValidateHostRoceMemDesc(memDesc, descLen));
        Hccl::ExchangeRdmaBufferDto dto;
        uint64_t pid = 0;
        CHK_RET(ParseMemDesc(memDesc, descLen, endpointDesc, pid, dto));
        return EncodeLegacyRoceMemDesc(dto, rdmaBlob);
    }
    CHK_RET(ReadPod(memDesc, descLen - sizeof(EndpointDesc), endpointDesc));
    const size_t blobLen = descLen - sizeof(EndpointDesc);
    rdmaBlob.assign(static_cast<const char*>(memDesc), blobLen);
    return HCCL_SUCCESS;
}

inline HcclResult ParseLegacyDeviceRoceMemDesc(const void* memDesc, EndpointDesc& endpointDesc,
    Hccl::ExchangeRdmaBufferDto& dto)
{
    uint8_t type = 0;
    void* addr = nullptr;
    uint64_t size = 0;
    void* devAddr = nullptr;
    hccl::RmaMemType memType = hccl::RmaMemType::TYPE_NUM;
    uint32_t lkey = 0;
    size_t offset = 0;
    CHK_RET(ReadPod(memDesc, offset, type));
    offset += sizeof(type);
    CHK_RET(ReadPod(memDesc, offset, addr));
    offset += sizeof(addr);
    CHK_RET(ReadPod(memDesc, offset, size));
    offset += sizeof(size);
    CHK_RET(ReadPod(memDesc, offset, devAddr));
    offset += sizeof(devAddr);
    CHK_RET(ReadPod(memDesc, offset, memType));
    offset += sizeof(memType);
    CHK_RET(ReadPod(memDesc, offset, lkey));
    offset += sizeof(lkey);
    CHK_RET(ReadPod(memDesc, offset, endpointDesc));
    const uintptr_t rdmaAddr = reinterpret_cast<uintptr_t>(devAddr);
    CHK_PRT_RET(type != static_cast<uint8_t>(hccl::RmaType::RDMA_RMA) || addr == nullptr || devAddr == nullptr
            || size == 0 || (memType != hccl::RmaMemType::DEVICE && memType != hccl::RmaMemType::HOST)
            || rdmaAddr > std::numeric_limits<uintptr_t>::max() - size,
        HCCL_ERROR("[RoceMemDescCodec] invalid legacy device descriptor"), HCCL_E_PARA);
    dto = Hccl::ExchangeRdmaBufferDto(rdmaAddr, size, lkey, "");
    return HCCL_SUCCESS;
}
} // namespace internal

inline HcclResult ParseDeviceRoceMemDesc(
    const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc, std::string& rdmaBlob)
{
    try {
        return internal::ParseDeviceRoceMemDescImpl(memDesc, descLen, endpointDesc, rdmaBlob);
    } catch (const std::exception& e) {
        HCCL_ERROR("[RoceMemDescCodec] failed to parse device descriptor, exception[%s]", e.what());
        return HCCL_E_INTERNAL;
    }
}

inline HcclResult ParseHostRoceMemDesc(const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc, uint64_t& pid,
    Hccl::ExchangeRdmaBufferDto& dto)
{
    try {
        if (descLen == LEGACY_ROCE_RDMA_BLOB_SIZE + sizeof(EndpointDesc)) {
            EndpointDesc legacyEndpoint{};
            if (internal::ReadPod(memDesc, LEGACY_ROCE_RDMA_BLOB_SIZE, legacyEndpoint) == HCCL_SUCCESS
                && legacyEndpoint.loc.locType == ENDPOINT_LOC_TYPE_DEVICE) {
                pid = 0;
                return internal::ParseLegacyDeviceRoceMemDesc(memDesc, endpointDesc, dto);
            }
        }
        return ParseMemDesc(memDesc, descLen, endpointDesc, pid, dto);
    } catch (const std::exception& e) {
        HCCL_ERROR("[RoceMemDescCodec] failed to parse host descriptor, exception[%s]", e.what());
        return HCCL_E_INTERNAL;
    }
}
} // namespace hcomm

#endif // ROCE_MEM_DESC_CODEC_H

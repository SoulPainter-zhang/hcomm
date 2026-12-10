/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>
#include <securec.h>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>

#define private public
#include "endpoint_remote_reged_mem_mgr.h"
#undef private

using namespace hcomm;

namespace {

// 构造 memDesc：DTO 序列化 + EndpointDesc + u64 pid（与 GetMemDesc 写入布局一致）
std::vector<char> BuildMemDesc(uintptr_t addr, uint64_t size, const EndpointDesc& ep, uint64_t pid)
{
    Hccl::ExchangeRdmaBufferDto dto(addr, size, 42U, "ut");
    Hccl::BinaryStream stream;
    dto.Serialize(stream);
    std::vector<char> desc;
    stream.Dump(desc);

    std::vector<char> tail(sizeof(EndpointDesc) + sizeof(uint64_t));
    EXPECT_EQ(memcpy_s(tail.data(), sizeof(EndpointDesc), &ep, sizeof(EndpointDesc)), EOK);
    EXPECT_EQ(memcpy_s(tail.data() + sizeof(EndpointDesc), sizeof(uint64_t), &pid, sizeof(pid)), EOK);
    desc.insert(desc.end(), tail.begin(), tail.end());
    return desc;
}

std::vector<char> BuildLegacyRoceDesc(
    void* addr, uint64_t size, void* devAddr, hccl::RmaMemType memType, uint32_t lkey, const EndpointDesc& ep)
{
    const u8 type = static_cast<u8>(hccl::RmaType::RDMA_RMA);
    std::vector<char> desc(LEGACY_ROCE_RDMA_BLOB_SIZE + sizeof(EndpointDesc), 0);
    size_t offset = 0;
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &type, sizeof(type)), EOK);
    offset += sizeof(type);
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &addr, sizeof(addr)), EOK);
    offset += sizeof(addr);
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &size, sizeof(size)), EOK);
    offset += sizeof(size);
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &devAddr, sizeof(devAddr)), EOK);
    offset += sizeof(devAddr);
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &memType, sizeof(memType)), EOK);
    offset += sizeof(memType);
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &lkey, sizeof(lkey)), EOK);
    offset += sizeof(lkey);
    EXPECT_EQ(memcpy_s(desc.data() + offset, desc.size() - offset, &ep, sizeof(ep)), EOK);
    return desc;
}

std::vector<char>
BuildUbMemDesc(uintptr_t addr, uint64_t size, HcclMemType memType, const EndpointDesc& ep, uint64_t pid)
{
    Hccl::ExchangeUbBufferDto dto(addr, size, memType, "ut", 0U, 0U, 0U);
    Hccl::BinaryStream stream;
    dto.Serialize(stream);
    std::vector<char> desc;
    stream.Dump(desc);

    std::vector<char> tail(sizeof(EndpointDesc) + sizeof(uint64_t));
    EXPECT_EQ(memcpy_s(tail.data(), sizeof(EndpointDesc), &ep, sizeof(EndpointDesc)), EOK);
    EXPECT_EQ(memcpy_s(tail.data() + sizeof(EndpointDesc), sizeof(uint64_t), &pid, sizeof(pid)), EOK);
    desc.insert(desc.end(), tail.begin(), tail.end());
    return desc;
}

} // namespace

class EndpointRemoteMemMgrTest : public testing::Test {
protected:
    void TearDown() override
    {
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_ParserThrows_Expect_ReturnErrorAndResetOutput)
{
    auto throwingParser = [](const void*, uint32_t, RemoteMemOwnerKey&, hccl::BufferKey<uintptr_t, u64>&, CommMemType&,
                              std::shared_ptr<Hccl::Serializable>&) -> HcclResult {
        throw std::runtime_error("invalid descriptor");
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, throwingParser, CreateRoceRemoteBuffer);
    HcommMem out{COMM_MEM_TYPE_HOST, reinterpret_cast<void*>(0x1), 1U};
    char desc[sizeof(EndpointDesc)] = {};
    EXPECT_EQ(mgr.MemoryImport(desc, sizeof(desc), &out), HCCL_E_INTERNAL);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_INVALID);
    EXPECT_EQ(out.addr, nullptr);
    EXPECT_EQ(out.size, 0U);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryUnimport_When_ParserThrows_Expect_ReturnError)
{
    auto throwingParser = [](const void*, uint32_t, RemoteMemOwnerKey&, hccl::BufferKey<uintptr_t, u64>&, CommMemType&,
                              std::shared_ptr<Hccl::Serializable>&) -> HcclResult {
        throw std::runtime_error("invalid descriptor");
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, throwingParser, CreateRoceRemoteBuffer);
    char desc[sizeof(EndpointDesc)] = {};
    EXPECT_EQ(mgr.MemoryUnimport(desc, sizeof(desc)), HCCL_E_INTERNAL);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_MemDescNull_Expect_Return_Ptr)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    HcommMem out{};
    EXPECT_EQ(mgr.MemoryImport(nullptr, 100U, &out), HCCL_E_PTR);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_OutMemNull_Expect_Return_Ptr)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    auto desc = BuildMemDesc(0x1000, 0x100, ep, 1234U);
    EXPECT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), nullptr), HCCL_E_PTR);
}

// 不带 pid 的旧格式 desc（长度不足）直接报错，强制两端同版本
TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_OldFormatDesc_Expect_Return_Internal)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    char buf[sizeof(EndpointDesc)] = {};
    EXPECT_EQ(memcpy_s(buf, sizeof(EndpointDesc), &ep, sizeof(EndpointDesc)), EOK);
    HcommMem out{};
    EXPECT_EQ(mgr.MemoryImport(buf, sizeof(EndpointDesc), &out), HCCL_E_INTERNAL);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_LegacyDeviceDesc_Expect_UseDevAddrAndKey)
{
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    auto desc = BuildLegacyRoceDesc(
        reinterpret_cast<void*>(0x1000), 0x100, reinterpret_cast<void*>(0x9000), hccl::RmaMemType::DEVICE, 42U, ep);
    RemoteMemOwnerKey owner{};
    hccl::BufferKey<uintptr_t, u64> key(0, 0);
    CommMemType memType = COMM_MEM_TYPE_INVALID;
    std::shared_ptr<Hccl::Serializable> dto;
    ASSERT_EQ(ParseRoceMemDesc(desc.data(), static_cast<uint32_t>(desc.size()), owner, key, memType, dto), HCCL_SUCCESS);
    const auto& parsed = dynamic_cast<const Hccl::ExchangeRdmaBufferDto&>(*dto);
    EXPECT_EQ(parsed.addr, 0x9000U);
    EXPECT_EQ(parsed.size, 0x100U);
    EXPECT_EQ(parsed.rkey, 42U);
    EXPECT_EQ(key.Addr(), static_cast<uintptr_t>(0x9000));
    EXPECT_EQ(owner.pid, 0U);
    EXPECT_EQ(std::memcmp(&owner.desc, &ep, sizeof(ep)), 0);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_LegacyDescRepeated_Expect_SameKeyForUnimport)
{
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    auto desc = BuildLegacyRoceDesc(
        reinterpret_cast<void*>(0x1000), 0x100, reinterpret_cast<void*>(0x9000), hccl::RmaMemType::DEVICE, 42U, ep);
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    HcommMem out{};
    ASSERT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_SUCCESS);
    ASSERT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_SUCCESS);
    EXPECT_EQ(out.addr, reinterpret_cast<void*>(0x9000));
    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), static_cast<uint32_t>(desc.size())), HCCL_SUCCESS);
    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), static_cast<uint32_t>(desc.size())), HCCL_SUCCESS);
    EXPECT_TRUE(mgr.remoteRmaBufferMgrs_.empty());
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_LegacyDescInvalid_Expect_ReturnPara)
{
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    auto desc = BuildLegacyRoceDesc(
        reinterpret_cast<void*>(0x1000), 0x100, reinterpret_cast<void*>(0x9000), hccl::RmaMemType::DEVICE, 42U, ep);
    const u8 invalidType = static_cast<u8>(hccl::RmaType::RMA_TYPE_RESERVED);
    ASSERT_EQ(memcpy_s(desc.data(), sizeof(invalidType), &invalidType, sizeof(invalidType)), EOK);
    RemoteMemOwnerKey owner{};
    hccl::BufferKey<uintptr_t, u64> key(0, 0);
    CommMemType memType = COMM_MEM_TYPE_INVALID;
    std::shared_ptr<Hccl::Serializable> dto;
    EXPECT_EQ(ParseRoceMemDesc(desc.data(), static_cast<uint32_t>(desc.size()), owner, key, memType, dto), HCCL_E_PARA);
    desc.pop_back();
    EXPECT_EQ(ParseRoceMemDesc(desc.data(), static_cast<uint32_t>(desc.size()), owner, key, memType, dto),
        HCCL_E_INTERNAL);
}

// 旧格式末尾没有合法 DEVICE endpoint 时，拒绝按 DTO 错位解析。
TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_OldFormatDescLongEnough_Expect_Return_Internal)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    Hccl::ExchangeRdmaBufferDto dto(0x1000, 0x100, 42U, "ut-mem-info");
    Hccl::BinaryStream stream;
    dto.Serialize(stream);
    std::vector<char> desc;
    stream.Dump(desc);
    std::vector<char> epTail(sizeof(EndpointDesc));
    EXPECT_EQ(memcpy_s(epTail.data(), sizeof(EndpointDesc), &ep, sizeof(EndpointDesc)), EOK);
    desc.insert(desc.end(), epTail.begin(), epTail.end());

    HcommMem out{};
    EXPECT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_E_INTERNAL);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.size(), 0U);
}

// 同 {endpointDesc, pid} 重复导入：幂等成功，ref 叠加，不报 E_AGAIN
TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_SameDescTwice_Expect_IdempotentRefInc)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    auto desc = BuildMemDesc(0x1000, 0x100, ep, 1234U);
    uint32_t descLen = static_cast<uint32_t>(desc.size());

    HcommMem out{};
    EXPECT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
    EXPECT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.size(), 1U);

    auto& bufferMgr = mgr.remoteRmaBufferMgrs_.begin()->second;
    ASSERT_NE(bufferMgr, nullptr);
    EXPECT_EQ(bufferMgr->size(), 1U);
    EXPECT_EQ(bufferMgr->Begin()->second.ref, 2U);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_RoceDescHasNoMemType_Expect_KeepCallerType)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    auto desc = BuildMemDesc(0x5800, 0x100, ep, 1234U);

    HcommMem out{COMM_MEM_TYPE_HOST, nullptr, 0};
    ASSERT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_SUCCESS);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_HOST);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_UbDeviceOrHost_Expect_Return_DescriptorMemType)
{
    struct TestCase {
        HcclMemType hcclType;
        CommMemType expectedType;
        uintptr_t addr;
    };
    const TestCase cases[] = {
        {HCCL_MEM_TYPE_DEVICE, COMM_MEM_TYPE_DEVICE, 0x6000},
        {HCCL_MEM_TYPE_HOST, COMM_MEM_TYPE_HOST, 0x7000},
    };

    EndpointDesc ep{};
    for (const auto& testCase : cases) {
        auto testUbCreator
            = [](RdmaHandle, const Hccl::Serializable& serializable) -> std::shared_ptr<Hccl::RemoteRmaBuffer> {
            const auto& dto = dynamic_cast<const Hccl::ExchangeUbBufferDto&>(serializable);
            return std::make_shared<Hccl::RemoteUbRmaBuffer>(
                dto.addr, dto.size, dto.tokenId, dto.tokenValue, dto.memType, dto.memInfo);
        };
        EndpointRemoteRegedMemMgr mgr(nullptr, ParseUbMemDesc, testUbCreator);
        auto desc = BuildUbMemDesc(testCase.addr, 0x100, testCase.hcclType, ep, 1234U);
        uint32_t descLen = static_cast<uint32_t>(desc.size());

        HcommMem out{};
        out.type = COMM_MEM_TYPE_INVALID;
        ASSERT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
        EXPECT_EQ(out.type, testCase.expectedType);
        EXPECT_EQ(out.addr, reinterpret_cast<void*>(testCase.addr));
        EXPECT_EQ(out.size, 0x100U);

        out.type = COMM_MEM_TYPE_INVALID;
        ASSERT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
        EXPECT_EQ(out.type, testCase.expectedType);
    }
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_UbMemTypeInvalid_Expect_Return_ParaAndResetOutput)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseUbMemDesc, CreateUbRemoteBuffer);
    EndpointDesc ep{};
    auto desc = BuildUbMemDesc(0x8000, 0x100, HCCL_MEM_TYPE_NUM, ep, 1234U);

    HcommMem out{COMM_MEM_TYPE_HOST, reinterpret_cast<void*>(0x1), 1U};
    EXPECT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_E_PARA);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_INVALID);
    EXPECT_EQ(out.addr, nullptr);
    EXPECT_EQ(out.size, 0U);
    EXPECT_TRUE(mgr.remoteRmaBufferMgrs_.empty());
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_ReusedUbMemTypeMismatch_Expect_Return_ParaAndKeepRef)
{
    uint32_t creatorCalls = 0;
    auto countingCreator =
        [&creatorCalls](RdmaHandle, const Hccl::Serializable& serializable) -> std::shared_ptr<Hccl::RemoteRmaBuffer> {
        creatorCalls++;
        const auto& dto = dynamic_cast<const Hccl::ExchangeUbBufferDto&>(serializable);
        return std::make_shared<Hccl::RemoteUbRmaBuffer>(
            dto.addr, dto.size, dto.tokenId, dto.tokenValue, dto.memType, dto.memInfo);
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseUbMemDesc, countingCreator);
    EndpointDesc ep{};
    auto deviceDesc = BuildUbMemDesc(0x9000, 0x100, HCCL_MEM_TYPE_DEVICE, ep, 1234U);
    auto hostDesc = BuildUbMemDesc(0x9000, 0x100, HCCL_MEM_TYPE_HOST, ep, 1234U);

    HcommMem out{};
    ASSERT_EQ(mgr.MemoryImport(deviceDesc.data(), static_cast<uint32_t>(deviceDesc.size()), &out), HCCL_SUCCESS);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_DEVICE);

    EXPECT_EQ(mgr.MemoryImport(hostDesc.data(), static_cast<uint32_t>(hostDesc.size()), &out), HCCL_E_PARA);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_INVALID);
    EXPECT_EQ(out.addr, nullptr);
    EXPECT_EQ(out.size, 0U);
    EXPECT_EQ(creatorCalls, 1U);

    auto& bufferMgr = mgr.remoteRmaBufferMgrs_.begin()->second;
    ASSERT_NE(bufferMgr, nullptr);
    ASSERT_EQ(bufferMgr->size(), 1U);
    EXPECT_EQ(bufferMgr->Begin()->second.ref, 1U);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryUnimport_When_UbMemTypeMismatch_Expect_ReturnParaAndKeepRef)
{
    auto testUbCreator
        = [](RdmaHandle, const Hccl::Serializable& serializable) -> std::shared_ptr<Hccl::RemoteRmaBuffer> {
        const auto& dto = dynamic_cast<const Hccl::ExchangeUbBufferDto&>(serializable);
        return std::make_shared<Hccl::RemoteUbRmaBuffer>(
            dto.addr, dto.size, dto.tokenId, dto.tokenValue, dto.memType, dto.memInfo);
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseUbMemDesc, testUbCreator);
    EndpointDesc ep{};
    auto deviceDesc = BuildUbMemDesc(0xa000, 0x100, HCCL_MEM_TYPE_DEVICE, ep, 1234U);
    auto hostDesc = BuildUbMemDesc(0xa000, 0x100, HCCL_MEM_TYPE_HOST, ep, 1234U);

    HcommMem out{};
    ASSERT_EQ(mgr.MemoryImport(deviceDesc.data(), static_cast<uint32_t>(deviceDesc.size()), &out), HCCL_SUCCESS);

    EXPECT_EQ(mgr.MemoryUnimport(hostDesc.data(), static_cast<uint32_t>(hostDesc.size())), HCCL_E_PARA);
    ASSERT_EQ(mgr.remoteRmaBufferMgrs_.size(), 1U);
    auto& bufferMgr = mgr.remoteRmaBufferMgrs_.begin()->second;
    ASSERT_NE(bufferMgr, nullptr);
    ASSERT_EQ(bufferMgr->size(), 1U);
    EXPECT_EQ(bufferMgr->Begin()->second.ref, 1U);

    EXPECT_EQ(mgr.MemoryUnimport(deviceDesc.data(), static_cast<uint32_t>(deviceDesc.size())), HCCL_SUCCESS);
    EXPECT_TRUE(mgr.remoteRmaBufferMgrs_.empty());
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_CreatorThrows_Expect_ResetOutput)
{
    auto throwingCreator = [](RdmaHandle, const Hccl::Serializable&) -> std::shared_ptr<Hccl::RemoteRmaBuffer> {
        throw std::runtime_error("creator failure");
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseUbMemDesc, throwingCreator);
    EndpointDesc ep{};
    auto desc = BuildUbMemDesc(0xb000, 0x100, HCCL_MEM_TYPE_DEVICE, ep, 1234U);

    HcommMem out{COMM_MEM_TYPE_HOST, reinterpret_cast<void*>(0x1), 1U};
    EXPECT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_E_PTR);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_INVALID);
    EXPECT_EQ(out.addr, nullptr);
    EXPECT_EQ(out.size, 0U);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_KeyOverlaps_Expect_ResetOutput)
{
    auto testUbCreator
        = [](RdmaHandle, const Hccl::Serializable& serializable) -> std::shared_ptr<Hccl::RemoteRmaBuffer> {
        const auto& dto = dynamic_cast<const Hccl::ExchangeUbBufferDto&>(serializable);
        return std::make_shared<Hccl::RemoteUbRmaBuffer>(
            dto.addr, dto.size, dto.tokenId, dto.tokenValue, dto.memType, dto.memInfo);
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseUbMemDesc, testUbCreator);
    EndpointDesc ep{};
    auto desc = BuildUbMemDesc(0xc000, 0x100, HCCL_MEM_TYPE_DEVICE, ep, 1234U);
    auto overlapDesc = BuildUbMemDesc(0xc080, 0x100, HCCL_MEM_TYPE_HOST, ep, 1234U);

    HcommMem out{};
    ASSERT_EQ(mgr.MemoryImport(desc.data(), static_cast<uint32_t>(desc.size()), &out), HCCL_SUCCESS);

    out = {COMM_MEM_TYPE_HOST, reinterpret_cast<void*>(0x1), 1U};
    EXPECT_EQ(mgr.MemoryImport(overlapDesc.data(), static_cast<uint32_t>(overlapDesc.size()), &out), HCCL_E_INTERNAL);
    EXPECT_EQ(out.type, COMM_MEM_TYPE_INVALID);
    EXPECT_EQ(out.addr, nullptr);
    EXPECT_EQ(out.size, 0U);
    ASSERT_EQ(mgr.remoteRmaBufferMgrs_.size(), 1U);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.begin()->second->size(), 1U);
}

// 重复导入跳过 creator_：creator 仅在首次导入调用一次（Ub 族 creator 含硬件 import，避免重复导入空转）
TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_Duplicate_Expect_CreatorCalledOnce)
{
    uint32_t creatorCalls = 0;
    auto countingCreator = [&creatorCalls](RdmaHandle handle, const Hccl::Serializable& dto) {
        creatorCalls++;
        return CreateRoceRemoteBuffer(handle, dto);
    };
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, countingCreator);
    EndpointDesc ep{};
    auto desc = BuildMemDesc(0x5000, 0x100, ep, 1234U);
    uint32_t descLen = static_cast<uint32_t>(desc.size());

    HcommMem out{};
    ASSERT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
    ASSERT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
    EXPECT_EQ(creatorCalls, 1U);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.begin()->second->Begin()->second.ref, 2U);

    // 两次 unimport 走对称的引用递减：第一次仅减引用，第二次真正删除
    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), descLen), HCCL_SUCCESS);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.begin()->second->size(), 1U);
    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), descLen), HCCL_SUCCESS);
    EXPECT_TRUE(mgr.remoteRmaBufferMgrs_.empty());
}

// 同 endpointDesc 不同 pid：各自独立管理，互不冲突
TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryImport_When_DifferentPid_Expect_SeparateOwners)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    auto desc1 = BuildMemDesc(0x2000, 0x100, ep, 1111U);
    auto desc2 = BuildMemDesc(0x2000, 0x100, ep, 2222U);

    HcommMem out{};
    EXPECT_EQ(mgr.MemoryImport(desc1.data(), static_cast<uint32_t>(desc1.size()), &out), HCCL_SUCCESS);
    EXPECT_EQ(mgr.MemoryImport(desc2.data(), static_cast<uint32_t>(desc2.size()), &out), HCCL_SUCCESS);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.size(), 2U);
}

// 两次导入后逐次 unimport：第一次只减引用，最后一次才真正删除并清理记录
TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryUnimport_When_LastRef_Expect_OwnerErased)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    auto desc = BuildMemDesc(0x3000, 0x100, ep, 1234U);
    uint32_t descLen = static_cast<uint32_t>(desc.size());

    HcommMem out{};
    ASSERT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);
    ASSERT_EQ(mgr.MemoryImport(desc.data(), descLen, &out), HCCL_SUCCESS);

    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), descLen), HCCL_SUCCESS);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.size(), 1U);
    EXPECT_EQ(mgr.remoteRmaBufferMgrs_.begin()->second->size(), 1U);

    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), descLen), HCCL_SUCCESS);
    EXPECT_TRUE(mgr.remoteRmaBufferMgrs_.empty());
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryUnimport_When_OwnerMissing_Expect_Return_NotFound)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EndpointDesc ep{};
    auto desc = BuildMemDesc(0x4000, 0x100, ep, 1234U);
    EXPECT_EQ(mgr.MemoryUnimport(desc.data(), static_cast<uint32_t>(desc.size())), HCCL_E_NOT_FOUND);
}

TEST_F(EndpointRemoteMemMgrTest, Ut_MemoryUnimport_When_MemDescNull_Expect_Return_Ptr)
{
    EndpointRemoteRegedMemMgr mgr(nullptr, ParseRoceMemDesc, CreateRoceRemoteBuffer);
    EXPECT_EQ(mgr.MemoryUnimport(nullptr, 100U), HCCL_E_PTR);
}

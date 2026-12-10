/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cast_utils.h"
#include <cerrno>
#include "host_cpu_roce_channel.h"
#include "hybrid_roce_exchange.h"
#include "endpoint.h"
#include "dpu_notify/dpu_notify_manager.h"
#include "hcomm_res.h"
#include "hcomm_c_adpt.h"
#include "exception_handler.h"
#include "cpu_roce_endpoint.h"
#include "adapter_error_manager_pub.h"
#include "../../sockets/socket_mgr.h"
#include "hccl_log_keywords.h"

// Orion
#include "orion_adapter_hccp.h"
#include "orion_adpt_utils.h"
#include "exchange_rdma_buffer_dto.h"
#include "rdma_handle_manager.h"
#include "exchange_rdma_conn_dto.h"
#include "sal.h"
#include "adapter_hccp.h"
#include "binary_stream.h"
#include "../../../../../legacy/ascend910/platform/resource/notify/notify_pool_impl.h"
#include "../../../../../base_comm/resources/hccp/inc/network/hccp_common.h"
#include "dfx_dlprof_function.h"
#include "user_remote_mem_getter.h"
#include "env_config/env_config_v2.h"

namespace hcomm {
constexpr u32 MEM_BLOCK_SIZE = 128;
constexpr uint16_t DEFAULT_LISTENING_PORT = 60001;
constexpr u32 SEND_RQE_COUNT = 16;
constexpr u32 DEFAULT_NOTIFY_WAIT_TIMEOUT_S = 30; // NotifyWait超时默认值（单位：秒）

HostCpuRoceChannel::HostCpuRoceChannel(EndpointHandle endpointHandle, HcommChannelDesc channelDesc)
    : endpointHandle_(endpointHandle),
      channelDesc_(channelDesc)
{
    if (channelDesc_.roceAttr.srcPortList != nullptr && channelDesc_.roceAttr.queueNum > 0) {
        srcPortBuf_.assign(
            channelDesc_.roceAttr.srcPortList, channelDesc_.roceAttr.srcPortList + channelDesc_.roceAttr.queueNum);
        channelDesc_.roceAttr.srcPortList = srcPortBuf_.data();
    }
}

HostCpuRoceChannel::~HostCpuRoceChannel()
{
    HcclResult ret;

    for (uint32_t i = 0; i < hccl::MEM_TYPE_RESERVED; i++) {
        if (hybridNotifyMrs_[i] != nullptr) {
            const int deregRet = IbvDeregMr(hybridNotifyMrs_[i]);
            if (deregRet != 0) {
                HCCL_ERROR("[~HostCpuRoceChannel] ibv_dereg_mr failed, ret=%d, type=%u", deregRet, i);
            }
            hybridNotifyMrs_[i] = nullptr;
        }
        localMemMsg_[i] = {};
        hybridNotifyValues_[i].reset();
    }

    ret = DpuNotifyManager::GetInstance().FreeNotifyIds(notifyNum_, localDpuNotifyIds_);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[HostCpuRoceChannel::~HostCpuRoceChannel] exception occurred, HcclResult=[%d]", ret);
    }

    if (channelDesc_.socket == nullptr && socket_ != nullptr && socketConfig_ != nullptr) {
        SocketMgr::GetInstance(devicePhyId_).DestroySocket(*socketConfig_);
        socket_ = nullptr;
    }
}

HcclResult HostCpuRoceChannel::ParseInputParam()
{
    // 1. 从 endpointHandle_，获得 localEp_ 和 rdmaHandle_
    CHK_PTR_NULL(endpointHandle_);
    HCCL_INFO(
        "[HostCpuRoceChannel][%s] Start. endpointHandle[0x%llx]", __func__, ReinterpretAs<uint64_t>(endpointHandle_));
    Endpoint* localEpPtr = ReinterpretAs<Endpoint*>(endpointHandle_);
    localEp_ = localEpPtr->GetEndpointDesc();
    rdmaHandle_ = localEpPtr->GetRdmaHandle();
    CHK_PTR_NULL(rdmaHandle_);

    // 2. 从 channelDesc_，获得 remoteEp_, socket_ 和 notifyNum
    remoteEp_ = channelDesc_.remoteEndpoint;
    socket_ = ReinterpretAs<Hccl::Socket*>(channelDesc_.socket);
    // If HIXL, socket is nullptr for now, will be built later.
    notifyNum_ = channelDesc_.notifyNum;

    if (channelDesc_.exchangeAllMems) { // true for HIXL, false for HCCL
        // 3. Get memHandles from endpoint
        HCCL_INFO("[HostCpuRoceChannel][%s] exchangeAllMems == True. Get memHandles from endpoint.", __func__);
        std::shared_ptr<Hccl::LocalRdmaRmaBuffer>* memHandles = nullptr;
        uint32_t memHandleNum = 0;
        CHK_RET(static_cast<HcclResult>(
            HcommMemGetAllMemHandles(endpointHandle_, ReinterpretAs<void**>(&memHandles), &memHandleNum)));
        HCCL_INFO("[HostCpuRoceChannel][%s] Got memHandleNum[%u].", __func__, memHandleNum);
        for (uint32_t i = 0; i < memHandleNum; ++i) {
            std::shared_ptr<Hccl::LocalRdmaRmaBuffer>& localRdmaBuffer = memHandles[i];
            CHK_SMART_PTR_NULL(localRdmaBuffer);
            Hccl::Buffer* buf = localRdmaBuffer->GetBuf();
            CHK_PTR_NULL(buf);
            HCCL_INFO(
                "[HostCpuRoceChannel][%s] Got memHandle No.%u: addr[0x%llx], size[0x%llx], memType[%d], memInfo[%s].",
                __func__, i, static_cast<unsigned long long>(localRdmaBuffer->GetAddr()),
                static_cast<unsigned long long>(localRdmaBuffer->GetSize()), static_cast<int>(buf->GetMemType()),
                buf->GetMemInfo().c_str());
            localRmaBuffers_.emplace_back(localRdmaBuffer.get());
        }
    } else {
        // 3. 从 channelDesc 的 memHandle，获得 bufs_
        HCCL_INFO("[HostCpuRoceChannel][%s] exchangeAllMems == false. Get memHandles from channelDesc.", __func__);
        CHK_PTR_NULL(channelDesc_.memHandles);
        for (uint32_t i = 0; i < channelDesc_.memHandleNum; ++i) {
            CHK_PTR_NULL(channelDesc_.memHandles[i]);
            auto* localRdmaBuffer = static_cast<Hccl::LocalRdmaRmaBuffer*>(channelDesc_.memHandles[i]);
            localRmaBuffers_.emplace_back(localRdmaBuffer);
        }
    }

    auto* localCpuRoceEpPtr = dynamic_cast<CpuRoceEndpoint*>(localEpPtr);
    if (localCpuRoceEpPtr == nullptr) {
        HCCL_ERROR("[HostCpuRoceChannel][%s] endpointHandle_ is not CpuRoceEndpoint.", __func__);
        return HCCL_E_INTERNAL;
    }
    CpuRoceEndpoint::Capabilities caps{};
    CHK_RET(localCpuRoceEpPtr->GetCapabilities(caps));
    maxMsgSize_ = caps.maxMsgSize;
    lbMax_ = caps.lbMax;
    constexpr uint64_t TWO_GB = 0x80000000ULL; // 2GB
    if (maxMsgSize_ > TWO_GB) {
        HCCL_RUN_WARNING(
            "[HostCpuRoceChannel][%s] maxMsgSize_[0x%llx] exceeds 2GB, value may be incorrect.", __func__, maxMsgSize_);
    }
    HCCL_INFO("[HostCpuRoceChannel][%s] maxMsgSize_[0x%llx].", __func__, maxMsgSize_);

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::StartListen()
{
    uint16_t port = channelDesc_.port;
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Start. EndpointHandle[0x%llx], port[%u]", __func__,
        ReinterpretAs<uint64_t>(endpointHandle_), port);
    if (port == 0) {
        port = DEFAULT_LISTENING_PORT;
        HCCL_INFO("[HostCpuRoceChannel::%s] channelDesc port is 0, use default port [%u]", __func__, port);
    }
    CHK_RET(static_cast<HcclResult>(HcommEndpointStartListen(endpointHandle_, port, nullptr)));
    HCCL_INFO("[HostCpuRoceChannel::%s] SUCCESS. port[%u].", __func__, port);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildSocket()
{
    if (socket_ != nullptr) {
        return HCCL_SUCCESS;
    }
    HCCL_INFO("[HostCpuRoceChannel::%s] socket ptr is NULL, rebuild Socket", __func__);

    Hccl::LinkData linkData = BuildDefaultLinkData();
    CHK_RET(EndpointDescPairToLinkData(localEp_, remoteEp_, linkData));
    HCCL_INFO("[HostCpuRoceChannel::%s] built linkData: %s", __func__, linkData.Describe().c_str());
    uint16_t port = channelDesc_.port;
    if (port == 0) {
        port = DEFAULT_LISTENING_PORT;
        HCCL_INFO("[HostCpuRoceChannel::%s] channelDesc port is 0, use default port [%u]", __func__, port);
    }
    std::string socketTag
        = (channelDesc_.channelName != nullptr) ? std::string(channelDesc_.channelName) : "AUTOMATIC_SOCKET_TAG";
    Hccl::SocketConfig socketConfig
        = (channelDesc_.role != HCOMM_SOCKET_ROLE_RESERVED) ?
              Hccl::SocketConfig(linkData, port, socketTag, channelDesc_.role == HCOMM_SOCKET_ROLE_SERVER) :
              Hccl::SocketConfig(linkData, port, socketTag);
    if (channelDesc_.channelName != nullptr && channelDesc_.channelName[0] != '\0') {
        socketConfig.SetHccpTag(socketTag);
    }
    SaveSocketConfig(socketConfig);
    CHK_RET(SocketMgr::GetInstance(devicePhyId_).GetSocket(*socketConfig_, socket_));
    HCCL_INFO("[HostCpuRoceChannel::%s] SUCCESS. port[%u].", __func__, port);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildConnection()
{
    u32 loopTimes = 0;
    if (lbMax_ > 0 && channelDesc_.roceAttr.queueNum == 1) { // 1825场景且默认qp数量
        loopTimes = lbMax_;
    } else {
        loopTimes = channelDesc_.roceAttr.queueNum;
    }
    for (u32 i = 0; i < loopTimes; i++) {
        std::unique_ptr<HostRdmaConnection> conn;
        EXCEPTION_CATCH(conn = std::make_unique<HostRdmaConnection>(socket_, rdmaHandle_), return HCCL_E_INTERNAL);
        CHK_PTR_NULL(conn);
        CHK_RET(conn->Init());
        Hccl::QpInfo& qpInfo = conn->GetQpInfo();
        if (lbMax_ > 0) {
            qpInfo.lbValue = i % lbMax_;
        }
        qpInfo.serviceLevel = channelDesc_.roceAttr.sl;
        qpInfo.trafficClass = channelDesc_.roceAttr.tc;
        qpInfo.retryCnt = channelDesc_.roceAttr.retryCnt;
        qpInfo.retryInterval = channelDesc_.roceAttr.retryInterval;
        qpInfo.udpSport = (!channelDesc_.exchangeAllMems && channelDesc_.roceAttr.srcPortList != nullptr) ?
                              static_cast<u32>(channelDesc_.roceAttr.srcPortList[i % channelDesc_.roceAttr.queueNum]) :
                              0;
        HCCL_INFO(
            "[HostCpuRoceChannel::BuildConnection] QpInfo[%u]: lbValue[%u], serviceLevel[%u], trafficClass[%u], "
            "retryCnt[%u], retryInterval[%u], udpSport[%u].",
            i, qpInfo.lbValue, qpInfo.serviceLevel, qpInfo.trafficClass, qpInfo.retryCnt, qpInfo.retryInterval,
            qpInfo.udpSport);
        connections_.emplace_back(std::move(conn));
    }
    connNum_ = connections_.size();
    wqeNums_.resize(connNum_, 0);
    HCCL_INFO("[HostCpuRoceChannel::BuildConnection] Success, Qp count = %u", connNum_);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildNotify()
{
    CHK_RET(DpuNotifyManager::GetInstance().AllocNotifyIds(notifyNum_, localDpuNotifyIds_));
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildBuffer()
{
    bufferNum_ = localRmaBuffers_.size();
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::Init()
{
    s32 devLogicId;
    CHK_RET(hrtGetDevice(&devLogicId));
    CHK_RET(hrtGetDevicePhyIdByIndex(static_cast<u32>(devLogicId), devicePhyId_));

    CHK_RET(ParseInputParam());
    // true for HIXL, false for HCCL
    if (channelDesc_.exchangeAllMems && channelDesc_.role != HCOMM_SOCKET_ROLE_CLIENT) {
        CHK_RET(StartListen());
    }
    CHK_RET(BuildSocket());
    CHK_RET(BuildConnection());
    CHK_RET(BuildNotify());
    CHK_RET(BuildBuffer());

    return HCCL_SUCCESS;
}

// 当前AICPU和框架没有改为返回错误码形式，所有暂时使用该方法转换
ChannelStatus HostCpuRoceChannel::GetStatus()
{
    ChannelStatus status;
    HcclResult ret = GetStatus(status);
    if (ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN) {
        HCCL_ERROR("[HostCpuRoceChannel::GetStatus] get status exception occurred, HcclResult=[%d]", ret);
        return ChannelStatus::FAILED;
    }
    return status;
}

HcclResult HostCpuRoceChannel::ProcessStatus()
{
    switch (channelStatus_) {
        case ChannelStatus::READY:
            return HCCL_SUCCESS;
        case ChannelStatus::SOCKET_TIMEOUT:
            HCCL_ERROR("[HostCpuRoceChannel::ProcessStatus] get socket timeout");
            return HCCL_E_ROCE_CONNECT;
        default:
            return HCCL_E_AGAIN;
    }
}

HcclResult HostCpuRoceChannel::SyncAfterModifyQp() const
{
    EXCEPTION_HANDLE_BEGIN
    // 告知对端ModifyQp完成
    uint8_t sendFlag = 1;
    CHK_PRT_RET(
        !socket_->Send(ReinterpretAs<void*>(&sendFlag), sizeof(sendFlag)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Send sendFlag failed", __func__), HCCL_E_NETWORK);
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Send sendFlag[%u] of data success. [%llu] bytes sent.", __func__, sendFlag,
        sizeof(sendFlag));

    // 等待对端ModifyQp完成
    uint8_t recvFlag = 0;
    CHK_PRT_RET(
        !socket_->Recv(ReinterpretAs<void*>(&recvFlag), sizeof(recvFlag)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Recv recvFlag failed", __func__), HCCL_E_NETWORK);
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Receive recvFlag[%u] of data success. [%llu] bytes received.", __func__, recvFlag,
        sizeof(recvFlag));
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::GetStatus(ChannelStatus& status)
{
    switch (rdmaStatus_) {
        case RdmaStatus::INIT:
            // 检查socket状态
            CHK_RET(CheckSocketStatus());
            break;
        case RdmaStatus::SOCKET_OK:
            CHK_RET(ExchangeCapability());
            rdmaStatus_ = RdmaStatus::CAP_EXCHANGED;
            break;
        case RdmaStatus::CAP_EXCHANGED:
            // 准备资源
            CHK_RET(CreateQp());
            rdmaStatus_ = RdmaStatus::QP_CREATED;
            break;
        case RdmaStatus::QP_CREATED:
            // 发送交换数据
            if (isHybridMode_) {
                CHK_RET(ExchangeDataHybird());
            } else {
                CHK_RET(ExchangeData());
            }
            rdmaStatus_ = RdmaStatus::DATA_EXCHANGE;
            break;
        case RdmaStatus::DATA_EXCHANGE:
            if (isHybridMode_) {
                CHK_RET(ConnectSingleQpHybrid([]() -> bool {
                    return 0;
                }));
            } else {
                CHK_RET(ModifyQp());
            }
            rdmaStatus_ = RdmaStatus::QP_MODIFIED;
            // modify完就不需要再轮询状态了，直接向下走准备Rqe的流程。
            [[fallthrough]];
        case RdmaStatus::QP_MODIFIED:
            if (!isHybridMode_) {
                CHK_RET(SyncAfterModifyQp());
            } else {
                HCCL_INFO("[HybridQp][stage=Ready] QP status ready; the Device transport has no QP sync byte.");
            }
            // Prepare Rqes
            if (!isHybridMode_) {
                for (uint32_t i = 0; i < SEND_RQE_COUNT; ++i) {
                    CHK_RET(IbvPostRecv());
                }
            }
            [[fallthrough]];
        default:
            rdmaStatus_ = RdmaStatus::CONN_OK;
            channelStatus_ = ChannelStatus::READY;
    }

    status = channelStatus_;
    return ProcessStatus();
}

HcclResult HostCpuRoceChannel::CheckSocketStatus()
{
    CHK_PTR_NULL(socket_);
    HCCL_DEBUG("[HostCpuRoceChannel::CheckSocketStatus] socket GetStatus start");
    Hccl::SocketStatus socketStatus = socket_->GetStatus(); // socket状态机
    HCCL_DEBUG("[HostCpuRoceChannel::CheckSocketStatus] socket status = %s", socketStatus.Describe().c_str());
    if (socketStatus == Hccl::SocketStatus::OK) {
        rdmaStatus_ = RdmaStatus::SOCKET_OK;
        channelStatus_ = ChannelStatus::SOCKET_OK;
    } else if (socketStatus == Hccl::SocketStatus::TIMEOUT) {
        channelStatus_ = ChannelStatus::SOCKET_TIMEOUT;
    }
    return HCCL_SUCCESS;
}

// 准备资源（创建QP）
HcclResult HostCpuRoceChannel::CreateQp()
{
    for (auto& conn : connections_) {
        CHK_PTR_NULL(conn);
        HcclResult ret = conn->CreateQp();
        if (ret == HCCL_E_AGAIN) {
            return HCCL_SUCCESS;
        }
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    HCCL_INFO("[HostCpuRoceChannel::%s] Success.", __func__);
    return HCCL_SUCCESS;
}

// 交换数据
HcclResult HostCpuRoceChannel::ExchangeData()
{
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Start to SendExchangeData, notifyNum=%u, bufferNum=%u, connNum=%u", __func__,
        notifyNum_, bufferNum_, connNum_);

    // 同步数据打包
    Hccl::BinaryStream binaryStream;
    NotifyVecPack(binaryStream);
    CHK_RET(BufferVecPack(binaryStream));
    CHK_RET(ConnVecPack(binaryStream));

    std::vector<char> sendData{};
    binaryStream.Dump(sendData);
    uint64_t sendSize = sendData.size();
    std::vector<char> recvData{};
    uint64_t recvSize = 0;

    EXCEPTION_HANDLE_BEGIN
    // 同步发送数据包尺寸
    CHK_PRT_RET(
        !socket_->Send(ReinterpretAs<void*>(&sendSize), sizeof(sendSize)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Send sendSize failed", __func__), HCCL_E_NETWORK);

    // 同步接收数据包尺寸
    CHK_PRT_RET(
        !socket_->Recv(ReinterpretAs<void*>(&recvSize), sizeof(recvSize)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Recv recvSize failed", __func__), HCCL_E_NETWORK);

    // 对端声明的数据长度不可信，为0或超过上限时拒绝分配，防止超大内存申请导致OOM
    CHK_PRT_RET(
        recvSize == 0 || recvSize > MAX_EXCHANGE_DATA_SIZE,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] recvSize[%llu] is invalid, limit[%llu]", __func__, recvSize,
            MAX_EXCHANGE_DATA_SIZE),
        HCCL_E_PARA);

    // 同步发送数据
    CHK_PRT_RET(
        !socket_->Send(ReinterpretAs<void*>(sendData.data()), sendSize),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Send exchange data failed", __func__), HCCL_E_NETWORK);

    // 同步接收数据
    recvData.resize(recvSize);
    CHK_PRT_RET(
        !socket_->Recv(ReinterpretAs<void*>(recvData.data()), recvSize),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Recv exchange data failed", __func__), HCCL_E_NETWORK);
    EXCEPTION_HANDLE_END

    // 同步数据解包
    Hccl::BinaryStream recvBinStream(recvData);
    // CHK_RET(HandshakeMsgUnpack(recvBinStream));
    CHK_RET(NotifyVecUnpack(recvBinStream));
    CHK_RET(RmtBufferVecUnpackProc(recvBinStream));
    CHK_RET(ConnVecUnpackProc(recvBinStream));

    HCCL_INFO("[HostCpuRoceChannel::%s] Success, send size[%llu], receive size[%llu].", __func__, sendSize, recvSize);
    return HCCL_SUCCESS;
}

void HostCpuRoceChannel::NotifyVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << notifyNum_;
    HCCL_INFO("start pack DpuRoceChannel notifyVec");
    u32 pos = 0;
    for (auto& it : localDpuNotifyIds_) {
        binaryStream << it;
        HCCL_INFO("pack notify pos=%u, notifyId=%u", pos, it);
        pos++;
    }
}

HcclResult HostCpuRoceChannel::BufferVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << bufferNum_;
    HCCL_INFO("[HostCpuRoceChannel::%s] start to pack RmaBuffers", __func__);
    u32 pos = 0;
    for (auto& it : localRmaBuffers_) {
        binaryStream << pos;
        if (it != nullptr) { // 非空的buffer，从buffer中获取 dto
            std::unique_ptr<Hccl::Serializable> dto = it->GetExchangeDto();
            if (dto == nullptr) {
                return HCCL_E_INTERNAL;
            }
            dto->Serialize(binaryStream);
            HCCL_INFO("pack buffer pos=%u dto %s", pos, dto->Describe().c_str());
        } else { // 空的buffer，dto所有字段为0(size=0)
            Hccl::ExchangeRdmaBufferDto exchangeDto;
            exchangeDto.Serialize(binaryStream);
            HCCL_INFO("pack buffer pos=%u, dto is null %s", pos, exchangeDto.Describe().c_str());
        }
        pos++;
    }
    HCCL_INFO("[HostCpuRoceChannel::%s] pack RmaBuffers finish", __func__);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ConnVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << connNum_;
    HCCL_INFO("[HostCpuRoceChannel::%s] start to pack connections", __func__);
    u32 pos = 0;
    binaryStream << channelDesc_.roceAttr.queueNum;
    for (auto& it : connections_) {
        binaryStream << pos;

        binaryStream << channelDesc_.roceAttr.retryCnt;
        binaryStream << channelDesc_.roceAttr.retryInterval;
        binaryStream << channelDesc_.roceAttr.sl;
        binaryStream << channelDesc_.roceAttr.tc;

        std::unique_ptr<Hccl::Serializable> dto = nullptr;
        CHK_RET(it->GetExchangeDto(dto));
        dto->Serialize(binaryStream);
        HCCL_INFO("pack connection pos=%u, dto %s", pos, dto->Describe().c_str());
        pos++;
    }
    HCCL_INFO("[HostCpuRoceChannel::%s] pack connections finish", __func__);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::RmtBufferVecUnpackProc(Hccl::BinaryStream& binaryStream)
{
    u32 rmtNum;
    binaryStream >> rmtNum;

    HCCL_INFO("[HostCpuRoceChannel::%s] bufferNum_=%u, rmtNum=%u", __func__, bufferNum_, rmtNum);

    // 对端声明的buffer数量不可信，超过上限时拒绝，防止直接resize导致超大内存申请
    CHK_PRT_RET(
        rmtNum > MAX_BUFFER_NUM,
        HCCL_ERROR("[HostCpuRoceChannel::%s] rmtNum[%u] exceeds maxNum[%u]", __func__, rmtNum, MAX_BUFFER_NUM),
        HCCL_E_PARA);

    rmtRmaBuffers_.resize(rmtNum);
    for (u32 i = 0; i < rmtNum; i++) {
        u32 pos;
        binaryStream >> pos;
        if (pos >= rmtNum) {
            HCCL_ERROR("[HostCpuRoceChannel::%s] pos=%u out of range (rmtNum=%u)", __func__, pos, rmtNum);
            return HCCL_E_INTERNAL;
        }
        Hccl::ExchangeRdmaBufferDto dto;
        dto.Deserialize(binaryStream);

        HCCL_INFO("[HostCpuRoceChannel::%s] pos=%u, dto %s", __func__, pos, dto.Describe().c_str());
        EXCEPTION_CATCH(
            rmtRmaBuffers_[pos] = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle_, dto),
            HCCL_ERROR(
                "[HostCpuRoceChannel::%s] make_unique<Hccl::RemoteRdmaRmaBuffer> throws an exception!", __func__);
            return HCCL_E_INTERNAL);
    }

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyVecUnpack(Hccl::BinaryStream& binaryStream)
{
    uint32_t notifySize = 0;
    binaryStream >> notifySize;
    if (notifySize != notifyNum_) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::NotifyVecUnpack] rmtNum=%u is not equal to localNum=%u", notifySize, notifyNum_);
        return HCCL_E_ROCE_CONNECT;
    }
    remoteDpuNotifyIds_.clear();
    u32 pos = 0;
    for (pos = 0; pos < notifySize; pos++) {
        uint32_t notifyId;
        binaryStream >> notifyId;
        remoteDpuNotifyIds_.push_back(notifyId);
    }
    HCCL_INFO("[HostCpuRoceChannel::NotifyVecUnpack] unpack dpuNotify");
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ConnVecUnpackProc(Hccl::BinaryStream& binaryStream)
{
    u32 rmtConnNum;
    binaryStream >> rmtConnNum;
    HCCL_INFO("start unpack conn, connNum=%u, rmtConnNum=%u", connNum_, rmtConnNum);
    if (connNum_ != rmtConnNum) {
        HCCL_ERROR("connNum=%u is not equal to rmtConnNum=%u", connNum_, rmtConnNum);
        return HCCL_E_ROCE_CONNECT;
    }

    uint32_t localQpNum = channelDesc_.roceAttr.queueNum;
    binaryStream >> channelDesc_.roceAttr.queueNum;
    if (localQpNum != channelDesc_.roceAttr.queueNum) {
        HCCL_ERROR("localQpNum[%u] is not equal to remoteQpNum[%u]", localQpNum, channelDesc_.roceAttr.queueNum);
        return HCCL_E_ROCE_CONNECT;
    }

    rmtConnDtos_.resize(rmtConnNum);
    for (u32 i = 0; i < rmtConnNum; i++) {
        u32 pos;
        binaryStream >> pos;
        binaryStream >> channelDesc_.roceAttr.retryCnt;
        binaryStream >> channelDesc_.roceAttr.retryInterval;
        binaryStream >> channelDesc_.roceAttr.sl;
        binaryStream >> channelDesc_.roceAttr.tc;
        rmtConnDtos_[i].Deserialize(binaryStream);
    }

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ModifyQp()
{
    HCCL_INFO(
        "[HostCpuRoceChannel::ModifyQp] Start. Modified QpInfo: serviceLevel[%u], trafficClass[%u], retryCnt[%u], "
        "retryInterval[%u].",
        channelDesc_.roceAttr.sl, channelDesc_.roceAttr.tc, channelDesc_.roceAttr.retryCnt,
        channelDesc_.roceAttr.retryInterval);
    for (uint32_t i = 0; i < connections_.size(); i++) {
        auto& conn = connections_[i];
        CHK_PTR_NULL(conn);
        CHK_RET(conn->ParseRmtExchangeDto(rmtConnDtos_[i]));
        Hccl::QpInfo& qpInfo = conn->GetQpInfo();
        qpInfo.serviceLevel = channelDesc_.roceAttr.sl;
        qpInfo.trafficClass = channelDesc_.roceAttr.tc;
        qpInfo.retryCnt = channelDesc_.roceAttr.retryCnt;
        qpInfo.retryInterval = channelDesc_.roceAttr.retryInterval;
        HcclResult ret = conn->ModifyQp();
        if (ret == HCCL_E_AGAIN) {
            return HCCL_SUCCESS;
        }
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    HCCL_INFO("[HostCpuRoceChannel::ModifyQp] Success, connection size[%zu].", connections_.size());
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    std::lock_guard<std::mutex> lock(remoteMemsMutex_);
    Hccl::RemoteMemCtx<std::unique_ptr<Hccl::RemoteRdmaRmaBuffer>> remoteMemCtx{
        cacheValid_, rmtRmaBuffers_, userRemoteMems_, memInfoCopies_, memInfoPointers_, remoteMem, memInfos, memNum};
    CHK_RET(GetRemoteUserMems(remoteMemCtx));
    return HCCL_SUCCESS;
}

std::vector<Hccl::QpInfo> HostCpuRoceChannel::GetQpInfos() const
{
    std::vector<Hccl::QpInfo> qpInfos;
    for (auto& rdmaConn : connections_) {
        qpInfos.emplace_back(rdmaConn->GetQpInfo());
    }
    return qpInfos;
}

std::string HostCpuRoceChannel::Describe() const
{
    std::string msg = "HostCpuRoceChannel{";
    msg += Hccl::StringFormat("notifyNum:%u, dpuNotifyList:[-]", notifyNum_);
    msg += Hccl::StringFormat(", bufferNum:%u, localRmaBuffers: [", bufferNum_);
    for (auto& buf : localRmaBuffers_) {
        msg += buf->Describe();
        msg += ", ";
    }
    msg += Hccl::StringFormat("], connNum:%u, connections:[", connNum_);
    for (auto& conn : connections_) {
        msg += conn->Describe();
        msg += ", ";
    }
    msg += Hccl::StringFormat("], rdmaHandle: %p, %s, ", rdmaHandle_, channelStatus_.Describe().c_str());

    if (socket_ != nullptr) {
        msg += socket_->Describe();
    }

    msg += ", ";
    // msg += attr_.Describe();
    return msg;
}

HcclResult HostCpuRoceChannel::SetDfxCallback(std::function<HcclResult(const Hccl::TaskParam&, u64)> callback)
{
    dfxCallback_ = callback;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::IbvPostRecv() const
{
    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] localRmaBuffer is Empty", __func__),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", __func__),
        HCCL_E_ROCE_CONNECT);

    // 准备wr
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        ibv_recv_wr recvWr{};
        ibv_recv_wr* recvbadWr = nullptr;
        ibv_sge recvsgList{};
        recvsgList.addr = localRmaBuffers_[0]->GetBufferInfo().first
                          + MEM_BLOCK_SIZE * i; // 本端起始地址，cclbuffer最小为1MB，足够使用
        recvsgList.length = MEM_BLOCK_SIZE;
        recvsgList.lkey = localRmaBuffers_[0]->GetLkey(); // 本端的访问秘钥
        recvWr.wr_id = i;
        recvWr.sg_list = &recvsgList;
        recvWr.next = nullptr;
        recvWr.num_sge = 1;

        int32_t ret = ibv_post_recv(qpInfo[i].qp, &recvWr, &recvbadWr);
        CHK_PRT_RET(
            ret == ENOMEM,
            HCCL_WARNING(
                "[HostCpuRoceChannel][%s] post recv wqe overflow. ret:%d, "
                "badWr->wr_id[%llu], badWr->sg_list->addr[%llu]",
                __func__, ret, recvbadWr->wr_id, recvbadWr->sg_list->addr),
            HCCL_E_AGAIN);

        CHK_PRT_RET(
            ret != 0,
            HCCL_ERROR(
                "[HostCpuRoceChannel][%s] ibv_post_recv failed. ret:%d, "
                "qp_state[%u] = [%u], badWr->wr_id[%llu], badWr->sg_list->addr[%llu]",
                __func__, ret, i, qpInfo[i].qp->state, recvbadWr->wr_id, recvbadWr->sg_list->addr),
            HCCL_E_NETWORK);
    }

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PrepareNotifyWrResource(
    uint32_t qpIdx, const uint64_t len, const uint32_t remoteNotifyIdx, struct ibv_send_wr& notifyRecordWr,
    Hccl::TaskParam& taskParam) const
{
    taskParam.beginTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    if (remoteNotifyIdx >= remoteDpuNotifyIds_.size()) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] remoteNotifyIdx[%u] out of the range of remoteDpuNotifyIds_[%zu].", __func__,
            remoteNotifyIdx, remoteDpuNotifyIds_.size());
        return HCCL_E_PARA;
    }
    uint32_t dpuNotifyId = remoteDpuNotifyIds_[remoteNotifyIdx];

    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] localRmaBuffer is Empty", __func__),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", __func__),
        HCCL_E_ROCE_CONNECT);

    // 构造send_WR
    notifyRecordWr.sg_list->addr = localRmaBuffers_[0]->GetBufferInfo().first; // 本端起始地址
    notifyRecordWr.sg_list->length = 0;                                        // 取的本端长度
    notifyRecordWr.sg_list->lkey = localRmaBuffers_[0]->GetLkey();             // 本端的访问秘钥
    notifyRecordWr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    notifyRecordWr.send_flags = IBV_SEND_SIGNALED;
    notifyRecordWr.imm_data = dpuNotifyId;
    notifyRecordWr.next = nullptr;
    notifyRecordWr.num_sge = 1;
    notifyRecordWr.wr_id = qpIdx; // 用户定义工作请求id，建议：设为有意义的值
    notifyRecordWr.wr.rdma.rkey = rmtRmaBuffers_[0]->GetRkey();                               // 远端秘钥
    notifyRecordWr.wr.rdma.remote_addr = static_cast<uint64_t>(rmtRmaBuffers_[0]->GetAddr()); // 远端地址

    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_INLINE_WRITE;
    taskParam.taskPara.DMA.dst = ReinterpretAs<void*>(static_cast<uint64_t>(rmtRmaBuffers_[0]->GetAddr()));
    taskParam.taskPara.DMA.size = len;
    taskParam.taskPara.DMA.notifyID = dpuNotifyId;
    taskParam.taskPara.DMA.notifyValue = 1;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ROCE;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_WRITE;
    return HCCL_SUCCESS;
}

hccl::MemType HostCpuRoceChannel::NotifyIdToMemtypeHybird(uint32_t remoteNotifyIdx) const
{
    if (remoteNotifyIdx == 0) {
        return hccl::MemType::ACK_NOTIFY_MEM;
    } else {
        return hccl::MemType::DATA_NOTIFY_MEM;
    }

    return hccl::MemType::DATA_NOTIFY_MEM;
}

HcclResult HostCpuRoceChannel::BuildNotifyWrHybird(const uint32_t remoteNotifyIdx, struct ibv_send_wr& notifRecordWr)
{
    CHK_PRT_RET(
        remoteNotifyIdx > 1U,
        HCCL_ERROR("[HostCpuRoceChannel::%s] unsupported notify index[%u]", __func__, remoteNotifyIdx), HCCL_E_PARA);
    hccl::MemType type = NotifyIdToMemtypeHybird(remoteNotifyIdx);
    CHK_PTR_NULL(notifRecordWr.sg_list);
    CHK_PTR_NULL(localMemMsg_[hccl::NOTIFY_SRC_MEM].addr);
    CHK_PTR_NULL(remoteMemMsg_[type].addr);

    notifRecordWr.sg_list->addr = ReinterpretAs<uint64_t>(localMemMsg_[hccl::NOTIFY_SRC_MEM].addr);
    notifRecordWr.sg_list->length = localMemMsg_[hccl::NOTIFY_SRC_MEM].len;
    notifRecordWr.sg_list->lkey = localMemMsg_[hccl::NOTIFY_SRC_MEM].lkey;
    notifRecordWr.opcode = IBV_WR_RDMA_WRITE;
    notifRecordWr.send_flags = IBV_SEND_SIGNALED;
    notifRecordWr.next = nullptr;
    notifRecordWr.num_sge = 1;
    notifRecordWr.wr_id = 0;
    notifRecordWr.wr.rdma.rkey = remoteMemMsg_[type].lkey;
    notifRecordWr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(remoteMemMsg_[type].addr);

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyRecord(const uint32_t remoteNotifyIdx)
{
    // 1.构造send_WR
    struct ibv_send_wr notifyRecordWr {};
    struct ibv_send_wr* sendbadWr = nullptr;
    struct ibv_sge sgList {};
    notifyRecordWr.sg_list = &sgList;
    Hccl::TaskParam taskParam{};

    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);

    // 3.调用ibv_post_send
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        if (isHybridMode_) {
            CHK_RET(BuildNotifyWrHybird(remoteNotifyIdx, notifyRecordWr));
        } else {
            CHK_RET(PrepareNotifyWrResource(i, MEM_BLOCK_SIZE, remoteNotifyIdx, notifyRecordWr, taskParam));
        }
        int32_t ret = ibv_post_send(qpInfo[i].qp, &notifyRecordWr, &sendbadWr);
        if (ret != 0 && sendbadWr == nullptr) {
            HCCL_ERROR("[HostCpuRoceChannel::%s] ibv_post_send failed while badWr is nullptr", __func__);
            return HCCL_E_INTERNAL;
        }
        CHK_PRT_RET(
            ret == ENOMEM,
            HCCL_WARNING(
                "[HostCpuRoceChannel][%s] post send wqe overflow. ret:%d, wqeNums_[%u]=%d, badWr->wr_id[%llu], "
                "badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], badWr->wr.ud.remote_qpn[%u]",
                __func__, ret, i, wqeNums_[i], sendbadWr->wr_id, sendbadWr->sg_list->addr,
                sendbadWr->wr.rdma.remote_addr, sendbadWr->wr.ud.remote_qpn),
            HCCL_E_AGAIN);

        CHK_PRT_RET(
            ret != 0,
            HCCL_ERROR(
                "[HostCpuRoceChannel][%s] ibv_post_send failed. ret:%d, badWr->wr_id[%llu], badWr->sg_list->addr[%llu],"
                " badWr->wr.rdma.remote_addr[%llu], badWr->wr.ud.remote_qpn[%u], wqeNums_[%u]=%d, qp_state[%u] = [%u]",
                __func__, ret, sendbadWr->wr_id, sendbadWr->sg_list->addr, sendbadWr->wr.rdma.remote_addr,
                sendbadWr->wr.ud.remote_qpn, i, wqeNums_[i], i, qpInfo[i].qp->state),
            HCCL_E_NETWORK);
        if (wqeNums_[i] == INT32_MAX) {
            HCCL_ERROR("[HostCpuRoceChannel::%s] wqeNums_[%u] has reached the maximum value of uint32_t.", __func__, i);
            return HCCL_E_INTERNAL;
        }
        wqeNums_[i]++;
    }

    taskParam.endTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    if (!isHybridMode_ && dfxCallback_ != nullptr) {
        return dfxCallback_(taskParam, ReinterpretAs<u64>(this));
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyWait(const uint32_t localNotifyIdx, const uint32_t timeout)
{
    Hccl::TaskParam taskParam{};
    taskParam.beginTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();

    if (isHybridMode_) {
        return NotifyWaitHybrid(localNotifyIdx, timeout);
    }

    CHK_PRT_RET(
        localNotifyIdx >= localDpuNotifyIds_.size(),
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] localNotifyIdx[%u] out of the range of localDpuNotifyIds_[%zu].", __func__,
            localNotifyIdx, localDpuNotifyIds_.size()),
        HCCL_E_PARA);

    uint32_t dpuNotifyId = localDpuNotifyIds_[localNotifyIdx];

    // 1. 准备WR
    struct ibv_wc wc {};
    std::lock_guard<std::mutex> lock(cq_mutex);
    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);

    Hccl::IpAddress remoteIp;
    (void)CommAddrToIpAddress(remoteEp_.commAddr, remoteIp);

    // 2.轮询rq_cq
    auto startTime = std::chrono::steady_clock::now();
    // timeout 减 5 秒，防止上层误报超时导致 DPU 错误报不上来
    uint32_t actualTimeout = (timeout > 5) ? (timeout - 5) : timeout;
    auto waitTime = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::seconds(actualTimeout));
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        CHK_PRT_RET(
            qpInfo[i].recvCq == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] recvCq[%u] is null", __func__, i),
            HCCL_E_INTERNAL);
        CHK_PRT_RET(
            qpInfo[i].qp == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] is null", __func__, i),
            HCCL_E_INTERNAL);
        CHK_PRT_RET(
            qpInfo[i].recvCq->context == nullptr,
            HCCL_ERROR("[HostCpuRoceChannel::%s] recvCq[%u]->context is null", __func__, i), HCCL_E_INTERNAL);

        while (true) {
            auto actualNum = ibv_poll_cq(qpInfo[i].recvCq, 1, &wc);
            if (actualNum < 0) {
                HCCL_ERROR(
                    "[HostCpuRoceChannel::%s] ibv_poll_cq err. actualNum=%d, qpInfo[%u].qp->qp_num[%u], "
                    "qp_state[%u]=[%u], remoteInfo{server[%u], deviceId[%u], deviceIp[%s]}",
                    __func__, actualNum, i, qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state,
                    remoteEp_.loc.device.serverIdx, remoteEp_.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                return HCCL_E_NETWORK;
            }

            if (actualNum > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    HCCL_ERROR(
                        "[HostCpuRoceChannel][%s] ibv_poll_cq return wc.status[%d], wc.opcode[%d], wc.vendorErr[%u], "
                        "wc.byteLen[%u], wc.wcFlags[%u], wc.sl[%u], qpInfo[%u].qp->qp_num[%u], qp_state[%u]=[%u], "
                        "remoteInfo{server[%u], deviceId[%u], deviceIp[%s]}",
                        __func__, wc.status, wc.opcode, wc.vendor_err, wc.byte_len, wc.wc_flags, wc.sl, i,
                        qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state, remoteEp_.loc.device.serverIdx,
                        remoteEp_.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                    return ReportWcStatusError(wc.status);
                }
                if (wc.imm_data != dpuNotifyId) {
                    HCCL_ERROR(
                        "[HostCpuRoceChannel::%s] polled cq unexpected. imm_data[%u] != dpuNotifyId[%u], "
                        "qpInfo[%u].qp->qp_num[%u], qp_state[%u]=[%u], remoteInfo{server[%u], deviceId[%u], "
                        "deviceIp[%s]}",
                        __func__, wc.imm_data, dpuNotifyId, i, qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state,
                        remoteEp_.loc.device.serverIdx, remoteEp_.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                    return HCCL_E_NETWORK;
                }
                HCCL_INFO("[HostCpuRoceChannel::NotifyWait] poll cq success");
                break;
            }

            if ((std::chrono::steady_clock::now() - startTime) >= waitTime) {
                HCCL_ERROR(
                    "[HostCpuRoceChannel][%s] call ibv_poll_cq timeout. actualNum=%d, localNotifyIdx[%u], "
                    "dpuNotifyId[%u], qpInfo[%u].qp->qp_num[%u], qp_state[%u]=[%u], remoteInfo{server[%u], "
                    "deviceId[%u], deviceIp[%s]}",
                    __func__, actualNum, localNotifyIdx, dpuNotifyId, i, qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state,
                    remoteEp_.loc.device.serverIdx, remoteEp_.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                return HCCL_E_TIMEOUT;
            }
        }
    }

    CHK_RET(IbvPostRecv());
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_NOTIFY_WAIT;
    taskParam.taskPara.Notify.notifyID = dpuNotifyId;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    if (dfxCallback_ != nullptr) {
        return dfxCallback_(taskParam, ReinterpretAs<u64>(this));
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ReportWcStatusError(enum ibv_wc_status status)
{
    Hccl::IpAddress localIp, remoteIp;
    (void)CommAddrToIpAddress(localEp_.commAddr, localIp);
    (void)CommAddrToIpAddress(remoteEp_.commAddr, remoteIp);
    RPT_INPUT_ERR(
        true, "EI0013",
        std::vector<std::string>(
            {"localServerId", "localDeviceId", "localDeviceIp", "remoteServerId", "remoteDeviceId", "remoteDeviceIp"}),
        std::vector<std::string>(
            {std::to_string(localEp_.loc.device.serverIdx), std::to_string(localEp_.loc.device.devPhyId),
             localIp.GetIpStr(), std::to_string(remoteEp_.loc.device.serverIdx),
             std::to_string(remoteEp_.loc.device.devPhyId), remoteIp.GetIpStr()}));
    HCCL_ERROR(
        "[%s][%s][%s] cqe error status[%u], localInfo{server[%s], deviceId[%s], deviceIp[%s]}, "
        "remoteInfo{server[%s], deviceId[%s], deviceIp[%s]}",
        LOG_KEYWORDS_TASK_EXEC.c_str(), LOG_KEYWORDS_RUN_FAILED.c_str(), LOG_KEYWORDS_CQE_ERROR.c_str(),
        static_cast<u32>(status), std::to_string(localEp_.loc.device.serverIdx).c_str(),
        std::to_string(localEp_.loc.device.devPhyId).c_str(), localIp.GetIpStr().c_str(),
        std::to_string(remoteEp_.loc.device.serverIdx).c_str(), std::to_string(remoteEp_.loc.device.devPhyId).c_str(),
        remoteIp.GetIpStr().c_str());
    return HCCL_E_NETWORK;
}

HcclResult HostCpuRoceChannel::PrepareWriteWrResource(
    const void* dst, const void* src, const uint64_t len, const uint32_t remoteNotifyIdx,
    struct ibv_send_wr& writeWithNotifyWr, Hccl::TaskParam& taskParam) const
{
    taskParam.beginTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    if (remoteNotifyIdx >= remoteDpuNotifyIds_.size()) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] remoteNotifyIdx[%u] out of the range of remoteDpuNotifyIds_[%zu].", __func__,
            remoteNotifyIdx, remoteDpuNotifyIds_.size());
        return HCCL_E_PARA;
    }
    uint32_t dpuNotifyId = remoteDpuNotifyIds_[remoteNotifyIdx];

    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] localRmaBuffer is Empty", __func__),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", __func__),
        HCCL_E_ROCE_CONNECT);

    // 1. 构造WR
    CHK_PRT_RET(
        len > UINT32_MAX, HCCL_ERROR("[HostCpuRoceChannel][%s] the len[%llu] exceeds the size of u32.", __func__, len),
        HCCL_E_PARA);

    size_t localIdx = 0;
    CHK_RET(FindLocalBuffer(ReinterpretAs<uint64_t>(src), len, localIdx));
    size_t rmtIdx = 0;
    CHK_RET(FindRemoteBuffer(ReinterpretAs<uint64_t>(dst), len, rmtIdx));

    writeWithNotifyWr.sg_list->addr = ReinterpretAs<uint64_t>(src); // 本端起始地址
    writeWithNotifyWr.sg_list->length = static_cast<uint32_t>(len);
    writeWithNotifyWr.sg_list->lkey = localRmaBuffers_[localIdx]->GetLkey(); // 本端的访问秘钥

    writeWithNotifyWr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    writeWithNotifyWr.send_flags = IBV_SEND_SIGNALED;
    writeWithNotifyWr.next = nullptr;
    writeWithNotifyWr.num_sge = 1;
    writeWithNotifyWr.wr_id = 0;
    writeWithNotifyWr.imm_data = dpuNotifyId;
    writeWithNotifyWr.wr.rdma.rkey = rmtRmaBuffers_[rmtIdx]->GetRkey();
    writeWithNotifyWr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(dst);

    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam.taskPara.DMA.src = src;
    taskParam.taskPara.DMA.dst = dst;
    taskParam.taskPara.DMA.size = len;
    taskParam.taskPara.DMA.notifyID = dpuNotifyId;
    taskParam.taskPara.DMA.notifyValue = 1;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ROCE;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_WRITE;
    return HCCL_SUCCESS;
}

HcclResult
HostCpuRoceChannel::WriteWithNotify(void* dst, const void* src, const uint64_t len, const uint32_t remoteNotifyIdx)
{
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[HostCpuRoceChannel::%s] maxMsgSize_ is 0, channel not initialized", __func__),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        GetQpInfos().empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);
    std::vector<int> wqeNumBefore = wqeNums_;

    if (isHybridMode_) {
        return WriteWithNotifyHybrid(dst, src, len, remoteNotifyIdx);
    }

    // 前 N-1 块: 普通 RDMA_WRITE
    uint64_t offset = 0;
    while (len - offset > maxMsgSize_) {
        CHK_RET(PostRdmaOp(
            __func__, IBV_WR_RDMA_WRITE, static_cast<const char*>(src) + offset, static_cast<const char*>(dst) + offset,
            maxMsgSize_));
        offset += maxMsgSize_;
    }

    // 尾块: RDMA_WRITE_WITH_IMM，携带 notify
    void* tailDst = static_cast<char*>(dst) + offset;
    const void* tailSrc = static_cast<const char*>(src) + offset;
    uint64_t tailLen = len - offset;

    // 计算每个qp需要发送的数据量
    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    uint32_t useQpNum = qpInfo.size();
    uint64_t tileLen = tailLen / useQpNum;
    uint64_t tileLenTail = tailLen - (useQpNum - 1) * tileLen;
    if ((qpInfo.size() != 1) && (tileLen != 0) && (tileLen < channelDesc_.roceAttr.qpThreshold)) {
        useQpNum = (tailLen - 1) / channelDesc_.roceAttr.qpThreshold
                   + 1; // 自适应选择QP数发送数据，保证每个qp分担的数据量满足最小阈值
        if (useQpNum > qpInfo.size()) {
            useQpNum = qpInfo.size();
        }
        tileLen = tailLen / useQpNum;
        tileLenTail = tailLen - (useQpNum - 1) * tileLen;
        HCCL_INFO(
            "[HostCpuRoceChannel::%s] The data allocated to each Qp (%u) is below the Qp Threshold (%u). "
            "the count of Qp for data sending is adaptively adjusted to %u.",
            __func__, tileLen, channelDesc_.roceAttr.qpThreshold, useQpNum);
    }

    // 构造 WR
    Hccl::TaskParam taskParam{};
    uint64_t wrLen;
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        if (i < useQpNum - 1) {
            wrLen = tileLen;
            offset = tileLen * i;
        } else if (i == useQpNum - 1) {
            wrLen = tileLenTail;
            offset = tileLen * i;
        } else {
            wrLen = 0;
            offset = 0;
        }
        struct ibv_send_wr writeWithNotifyWr {};
        struct ibv_sge sgList {};
        writeWithNotifyWr.sg_list = &sgList;
        CHK_RET(PrepareWriteWrResource(
            static_cast<char*>(tailDst) + offset, static_cast<const char*>(tailSrc) + offset, wrLen, remoteNotifyIdx,
            writeWithNotifyWr, taskParam));
        CHK_RET(PostAndCheckSend(qpInfo[i].qp, i, __func__, writeWithNotifyWr));
        HCCL_DEBUG(
            "[HostCpuRoceChannel::%s] SUCCESS. qp[%u], wrlen[0x%llx], newWqe[%u], wqeNums_[%u].", __func__, i, wrLen,
            wqeNums_[i] - wqeNumBefore[i], wqeNums_[i]);
    }
    fenceFlag_ = false;
    taskParam.endTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    if (dfxCallback_ != nullptr) {
        return dfxCallback_(taskParam, ReinterpretAs<u64>(this));
    }

    return HCCL_SUCCESS;
}

void HostCpuRoceChannel::BuildRdmaWr(
    [[maybe_unused]] const char* caller, ibv_wr_opcode opcode, const void* localAddr, const void* remoteAddr,
    uint64_t len, size_t localIdx, size_t rmtIdx, struct ibv_send_wr& wr, struct ibv_sge& sg) const
{
    wr.sg_list = &sg;
    wr.sg_list->addr = ReinterpretAs<uint64_t>(localAddr);
    wr.sg_list->length = static_cast<uint32_t>(len);
    wr.sg_list->lkey = localRmaBuffers_[localIdx]->GetLkey();

    wr.opcode = opcode;
    wr.send_flags = fenceFlag_ ? static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE) : IBV_SEND_SIGNALED;
    wr.next = nullptr;
    wr.num_sge = 1;
    wr.wr_id = 0;
    wr.wr.rdma.rkey = rmtRmaBuffers_[rmtIdx]->GetRkey();
    wr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(remoteAddr);
}

HcclResult HostCpuRoceChannel::PostAndCheckSend(
    struct ibv_qp* qp, const uint32_t qpIdx, const char* caller, struct ibv_send_wr& wr)
{
    struct ibv_send_wr* badWr = nullptr;
    s32 ret = ibv_post_send(qp, &wr, &badWr);
    if (ret != 0 && badWr == nullptr) {
        HCCL_ERROR("[HostCpuRoceChannel::%s] ibv_post_send failed while badWr is nullptr", caller);
        return HCCL_E_INTERNAL;
    }
    CHK_PRT_RET(
        ret == ENOMEM,
        HCCL_WARNING(
            "[HostCpuRoceChannel::%s] post send wqe overflow. ret:%d, "
            "badWr->wr_id[%llu], badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], "
            "badWr->wr.ud.remote_qpn[%u]",
            caller, ret, badWr->wr_id, badWr->sg_list->addr, badWr->wr.rdma.remote_addr, badWr->wr.ud.remote_qpn),
        HCCL_E_AGAIN);
    CHK_PRT_RET(
        ret != 0,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] ibv_post_send failed. ret:%d, "
            "badWr->wr_id[%llu], badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], "
            "badWr->wr.ud.remote_qpn[%u]",
            caller, ret, badWr->wr_id, badWr->sg_list->addr, badWr->wr.rdma.remote_addr, badWr->wr.ud.remote_qpn),
        HCCL_E_NETWORK);
    CHK_PRT_RET(
        wqeNums_[qpIdx] == INT32_MAX,
        HCCL_ERROR("[HostCpuRoceChannel::%s] wqeNums_[%u] has reached the maximum value of uint32_t.", caller, qpIdx),
        HCCL_E_INTERNAL);
    wqeNums_[qpIdx]++;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PostRdmaOp(
    const char* caller, ibv_wr_opcode opcode, const void* localAddr, const void* remoteAddr, const uint64_t len)
{
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Slice START. localAddr[%p], remoteAddr[%p], len[0x%llx].", caller, localAddr,
        remoteAddr, len);

    CHK_PRT_RET(
        GetQpInfos().empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", caller), HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] localRmaBuffer is Empty", caller),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", caller),
        HCCL_E_ROCE_CONNECT);
    if (len > maxMsgSize_) {
        HCCL_WARNING(
            "[HostCpuRoceChannel::%s] len[0x%llx] exceeds maxMsgSize_[0x%llx], caller should slice before posting.",
            caller, len, maxMsgSize_);
    }

    // 1. 查找 buffer 索引
    auto startTime = std::chrono::steady_clock::now();
    size_t localIdx = 0;
    CHK_RET(FindLocalBuffer(ReinterpretAs<uint64_t>(localAddr), len, localIdx));
    size_t rmtIdx = 0;
    CHK_RET(FindRemoteBuffer(ReinterpretAs<uint64_t>(remoteAddr), len, rmtIdx));
    auto endTime = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(endTime - startTime).count();
    HCCL_DEBUG("[HostCpuRoceChannel::%s] check buffer takes time [%ld]us", caller, elapsed);

    // 2. 构造 WR 并发送
    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    uint32_t useQpNum = qpInfo.size();
    uint64_t tileLen = len / useQpNum;
    uint64_t tileLenTail = len - (useQpNum - 1) * tileLen;
    if ((tileLen != 0) && (tileLen < channelDesc_.roceAttr.qpThreshold)) {
        useQpNum = (len - 1) / channelDesc_.roceAttr.qpThreshold
                   + 1; // 自适应选择QP数发送数据，保证每个qp分担的数据量满足最小阈值
        if (useQpNum > qpInfo.size()) {
            useQpNum = qpInfo.size();
        }
        tileLen = len / useQpNum;
        tileLenTail = len - (useQpNum - 1) * tileLen;
        HCCL_INFO(
            "[HostCpuRoceChannel::%s] The data allocated to each Qp (%u) is below the Qp Threshold (%u). "
            "the count of Qp for data sending is adaptively adjusted to %u.",
            __func__, tileLen, channelDesc_.roceAttr.qpThreshold, useQpNum);
    }

    uint64_t wrLen, offset;
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        if (i < useQpNum - 1) {
            wrLen = tileLen;
            offset = tileLen * i;
        } else if (i == useQpNum - 1) {
            wrLen = tileLenTail;
            offset = tileLen * i;
        } else {
            wrLen = 0;
            offset = 0;
        }

        struct ibv_send_wr wr {};
        struct ibv_sge sg;
        BuildRdmaWr(
            caller, opcode, static_cast<const char*>(localAddr) + offset, static_cast<const char*>(remoteAddr) + offset,
            wrLen, localIdx, rmtIdx, wr, sg);
        CHK_RET(PostAndCheckSend(qpInfo[i].qp, i, caller, wr));
        HCCL_INFO(
            "[HostCpuRoceChannel::%s] Slice SUCCESS. qp[%u] wrLen[0x%llx], wqeNums_[%u]=%d", caller, i, wrLen, i,
            wqeNums_[i]);
    }
    fenceFlag_ = false;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::Write(void* dst, const void* src, const uint64_t len)
{
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[HostCpuRoceChannel::%s] maxMsgSize_ is 0, channel not initialized", __func__),
        HCCL_E_INTERNAL);
    HCCL_INFO("[HostCpuRoceChannel::%s] START. dst[%p], src[%p], len[0x%llx].", __func__, dst, src, len);
    std::vector<int> wqeNumBefore = wqeNums_;
    uint64_t offset = 0;
    while (offset < len) {
        uint64_t chunkLen = std::min(len - offset, maxMsgSize_);
        CHK_RET(PostRdmaOp(
            __func__, IBV_WR_RDMA_WRITE, static_cast<const char*>(src) + offset, static_cast<const char*>(dst) + offset,
            chunkLen));
        offset += chunkLen;
    }
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] SUCCESS. len[0x%llx], newWqe[%d], wqeNums_[%d].", __func__, len,
        wqeNums_[0] - wqeNumBefore[0], wqeNums_[0]);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::Read(void* dst, const void* src, const uint64_t len)
{
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[HostCpuRoceChannel::%s] maxMsgSize_ is 0, channel not initialized", __func__),
        HCCL_E_INTERNAL);
    HCCL_INFO("[HostCpuRoceChannel::%s] START. dst[%p], src[%p], len[0x%llx].", __func__, dst, src, len);
    std::vector<int> wqeNumBefore = wqeNums_;
    uint64_t offset = 0;
    while (offset < len) {
        uint64_t chunkLen = std::min(len - offset, maxMsgSize_);
        CHK_RET(PostRdmaOp(
            __func__, IBV_WR_RDMA_READ, static_cast<char*>(dst) + offset, static_cast<const char*>(src) + offset,
            chunkLen));
        offset += chunkLen;
    }
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] SUCCESS. len[0x%llx], newWqe[%d], wqeNums_[%d].", __func__, len,
        wqeNums_[0] - wqeNumBefore[0], wqeNums_[0]);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::FindLocalBuffer(const uint64_t addr, const uint64_t len, size_t& targetIdx) const
{
    uint64_t bufSize = 0;
    for (size_t i = 0; i < localRmaBuffers_.size(); ++i) {
        CHK_PTR_NULL(localRmaBuffers_[i]);
        uint64_t bufAddr = localRmaBuffers_[i]->GetBufferInfo().first;
        bufSize = localRmaBuffers_[i]->GetBufferInfo().second;
        if (IsMemoryRangeInside(addr, len, bufAddr, bufSize)) {
            targetIdx = i;
            return HCCL_SUCCESS;
        }
    }
    HCCL_ERROR(
        "[HostCpuRoceChannel::%s] FAIL. Cannot find target buffer addr[0x%llx], len[0x%llx].", __func__, addr, len);
    return HCCL_E_NOT_FOUND;
}

HcclResult HostCpuRoceChannel::FindRemoteBuffer(const uint64_t addr, const uint64_t len, size_t& targetIdx) const
{
    uint64_t bufSize = 0;
    for (size_t i = 0; i < rmtRmaBuffers_.size(); ++i) {
        CHK_PTR_NULL(rmtRmaBuffers_[i]);
        uint64_t bufAddr = static_cast<uint64_t>(rmtRmaBuffers_[i]->GetAddr());
        bufSize = rmtRmaBuffers_[i]->GetSize();
        if (IsMemoryRangeInside(addr, len, bufAddr, bufSize)) {
            targetIdx = i;
            return HCCL_SUCCESS;
        }
    }
    HCCL_ERROR(
        "[HostCpuRoceChannel::%s] FAIL. Cannot find target buffer addr[0x%llx], len[0x%llx].", __func__, addr, len);
    return HCCL_E_NOT_FOUND;
}

HcclResult HostCpuRoceChannel::WaitForWqeCompletion()
{
    const std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);
    uint32_t fenceCount = 0;
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        if (wqeNums_[i] == 0) {
            fenceCount += 1;
        }
    }
    if (fenceCount == qpInfo.size()) {
        HCCL_INFO("[HostCpuRoceChannel::%s] SUCCESS. elements in wqeNums_ are 0.", __func__);
        return HCCL_SUCCESS;
    }

    // timeout 减 5 秒，防止上层误报超时导致 DPU 错误报不上来
    const uint64_t execTimeout = Hccl::EnvConfig::GetInstance().GetRtsConfig().GetExecTimeOut();
    const uint64_t actualTimeoutSec = (execTimeout > 5) ? (execTimeout - 5) : execTimeout;
    const uint64_t timeoutMs = actualTimeoutSec * 1000ULL;
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        CHK_RET(WaitForSingleQpWqeCompletion(qpInfo[i], i, timeoutMs));
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CheckQpInfoForPolling(const Hccl::QpInfo& qpInfo, uint32_t qpIdx) const
{
    CHK_PRT_RET(
        qpInfo.sendCq == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] sendCq is null", __func__, qpIdx),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        qpInfo.qp == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] is null", __func__, qpIdx), HCCL_E_INTERNAL);
    CHK_PRT_RET(
        qpInfo.sendCq->context == nullptr,
        HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] sendCq->context is null", __func__, qpIdx), HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CheckPollCqResult(
    const Hccl::QpInfo& qpInfo, uint32_t qpIdx, int actualNum, const struct ibv_wc* wc) const
{
    if (actualNum < 0) {
        HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] ibv_poll_cq failed. actualNum: %d.", __func__, qpIdx, actualNum);
        return HCCL_E_NETWORK;
    }
    if (actualNum > wqeNums_[qpIdx]) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] qp[%u] ibv_poll_cq polled more completions (%d) than expected (%d).", __func__,
            qpIdx, actualNum, wqeNums_[qpIdx]);
        return HCCL_E_INTERNAL;
    }
    for (int i = 0; i < actualNum; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            HCCL_ERROR(
                "[HostCpuRoceChannel::%s] ibv_poll_cq error. wc[%d] status[%d], opcode[%d], vendorErr[%u], "
                "byteLen[%u], wcFlags[%u], sl[%u]. qpInfo[%u].qp->qp_num[%u]",
                __func__, i, wc[i].status, wc[i].opcode, wc[i].vendor_err, wc[i].byte_len, wc[i].wc_flags, wc[i].sl,
                qpIdx, qpInfo.qp->qp_num);
            return HCCL_E_NETWORK;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult
HostCpuRoceChannel::WaitForSingleQpWqeCompletion(const Hccl::QpInfo& qpInfo, uint32_t qpIdx, uint64_t timeoutMs)
{
    CHK_RET(CheckQpInfoForPolling(qpInfo, qpIdx));
    std::vector<struct ibv_wc> wc(wqeNums_[qpIdx]);
    const auto timeout = std::chrono::milliseconds(timeoutMs);
    auto startTime = std::chrono::steady_clock::now();
    while (true) {
        const int actualNum = IbvPollCq(qpInfo.sendCq, wqeNums_[qpIdx], wc.data());
        CHK_RET(CheckPollCqResult(qpInfo, qpIdx, actualNum, wc.data()));
        if (actualNum > 0) {
            wqeNums_[qpIdx] -= actualNum;
            if (wqeNums_[qpIdx] == 0) {
                break;
            }
            startTime = std::chrono::steady_clock::now();
        }
        CHK_PRT_RET(
            (std::chrono::steady_clock::now() - startTime) >= timeout,
            HCCL_ERROR(
                "[HostCpuRoceChannel][%s] qp[%u] call ibv_poll_cq timeout, remaining wqeNum[%u].", __func__, qpIdx,
                wqeNums_[qpIdx]),
            HCCL_E_TIMEOUT);
    }
    wqeNums_[qpIdx] = 0;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ChannelFence()
{
    std::lock_guard<std::mutex> lock(sendCq_mutex);
    Hccl::TaskParam taskParam{};
    taskParam.beginTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    HcclResult ret = WaitForWqeCompletion();
    if (ret != HCCL_SUCCESS) {
        return ret;
    }
    fenceFlag_ = true;

    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    taskParam.taskPara.Notify.notifyID = INVALID_U64;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = Hccl::DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    if (dfxCallback_ != nullptr) {
        return dfxCallback_(taskParam, ReinterpretAs<u64>(this));
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ChannelDrain()
{
    std::lock_guard<std::mutex> lock(sendCq_mutex);
    HCCL_INFO("[HostCpuRoceChannel::%s] ChannelDrain start, qpNum[%zu]", __func__, wqeNums_.size());
    return WaitForWqeCompletion();
}

HcclResult HostCpuRoceChannel::GetNotifyNum(uint32_t* notifyNum) const
{
    CHK_PTR_NULL(notifyNum);
    *notifyNum = notifyNum_;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::GetHcclBuffer(void*& addr, uint64_t& size)
{
    if (rmtRmaBuffers_.empty()) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] remote buffer is empty, please check if channel complete exchange data",
            __func__);
        return HCCL_E_INTERNAL;
    }
    addr = ReinterpretAs<void*>(rmtRmaBuffers_[0]->GetAddr());
    size = static_cast<uint64_t>(rmtRmaBuffers_[0]->GetSize());
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::Clean() { return HCCL_SUCCESS; }

HcclResult HostCpuRoceChannel::Resume() { return HCCL_SUCCESS; }

constexpr u32 DEFAULT_LOCAL_NOTIFY_ACCESS = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
constexpr u32 DEFAULT_LOCAL_NOTIFY_SIZE = 4;
HcclResult HostCpuRoceChannel::CreateNotifyHybird(hccl::MemType notifyType, uint32_t notifyId)
{
    const uint32_t type = static_cast<uint32_t>(notifyType);
    HCCL_INFO(
        "[HybridHost][stage=CreateNotify] begin, type=%u, notifyId=%u, size=%u", type, notifyId,
        DEFAULT_LOCAL_NOTIFY_SIZE);
    CHK_PRT_RET(
        type >= static_cast<uint32_t>(hccl::MEM_TYPE_RESERVED),
        HCCL_ERROR("[HostCpuRoceChannel::CreateNotifyHybird] invalid notify type=%u", type), HCCL_E_PARA);
    CHK_PRT_RET(
        hybridNotifyMrs_[type] != nullptr || hybridNotifyValues_[type] != nullptr,
        HCCL_ERROR("[HostCpuRoceChannel::CreateNotifyHybird] notify type=%u already exists", type), HCCL_E_PARA);
    localNotifyAccess_ = DEFAULT_LOCAL_NOTIFY_ACCESS;
    localNotifySize_ = DEFAULT_LOCAL_NOTIFY_SIZE;
    CHK_PRT_RET(
        connections_.size() != 1U || connections_[0] == nullptr,
        HCCL_ERROR("[HostCpuRoceChannel::CreateNotifyHybird] exactly one valid connection is required"),
        HCCL_E_INTERNAL);
    const auto qpInfo = connections_[0]->GetQpInfo();
    CHK_PRT_RET(
        qpInfo.qp == nullptr || qpInfo.qp->pd == nullptr,
        HCCL_ERROR("[HostCpuRoceChannel::CreateNotifyHybird] QP or PD is null"), HCCL_E_INTERNAL);

    std::unique_ptr<std::atomic<uint32_t>> notifyValue(new (std::nothrow) std::atomic<uint32_t>(0U));
    CHK_PTR_NULL(notifyValue);
    errno = 0;
    HCCL_INFO("[HybridHost][stage=IbvRegMr] begin, type=%u, pd=%p, size=%u", type, qpInfo.qp->pd, localNotifySize_);
    ibv_mr* mr = IbvRegMr(qpInfo.qp->pd, notifyValue.get(), localNotifySize_, localNotifyAccess_);
    HCCL_INFO("[HybridHost][stage=IbvRegMr] end, type=%u, mr=%p, errno=%d", type, mr, errno);
    CHK_PRT_RET(
        mr == nullptr,
        HCCL_ERROR(
            "[HostCpuRoceChannel::CreateNotifyHybird] ibv_reg_mr failed, errno=%d, size=%u", errno, localNotifySize_),
        HCCL_E_MEMORY);

    hybridNotifyMrs_[notifyType] = mr;
    localMemMsg_[notifyType].addr = notifyValue.get();
    localMemMsg_[notifyType].lkey = mr->lkey;
    localMemMsg_[notifyType].memType = notifyType;
    localMemMsg_[notifyType].len = localNotifySize_;
    localMemMsg_[notifyType].notifyId = notifyId;
    localMemMsg_[notifyType].mrRegFlag = 1;
    hybridNotifyValues_[notifyType] = std::move(notifyValue);
    HCCL_INFO("[HybridHost][stage=CreateNotify] complete, type=%u, notifyId=%u", type, notifyId);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CreateNotifyValueBufferHybird()
{
    if (CreateNotifyHybird(hccl::MemType::NOTIFY_SRC_MEM, hccl::MemType::NOTIFY_SRC_MEM) != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::CreateNotifyValueBufferHybird]Create host notify fail, type=%d",
            hccl::MemType::NOTIFY_SRC_MEM);
        return HCCL_E_MEMORY;
    }
    hybridNotifyValues_[hccl::MemType::NOTIFY_SRC_MEM]->store(1U, std::memory_order_release);
    return HCCL_SUCCESS;
}

HcclResult
HostCpuRoceChannel::CreateNotifyBufferHybird(hccl::MemType notifyType, uint32_t notifyId, u8*& data, u64& size)
{
    CHK_PTR_NULL(data);
    CHK_PRT_RET(
        size < sizeof(hccl::MemMsg),
        HCCL_ERROR("[HostCpuRoceChannel::CreateNotifyBufferHybird] insufficient buffer, size=%llu", size), HCCL_E_PARA);
    if (CreateNotifyHybird(notifyType, notifyId) != HCCL_SUCCESS) {
        HCCL_ERROR("[HostCpuRoceChannel::CreateNotifyBufferHybird]Create host notify buffer fail, type=%d", notifyType);
        return HCCL_E_MEMORY;
    }

    CHK_SAFETY_FUNC_RET(memcpy_s(data, size, ReinterpretAs<void*>(&localMemMsg_[notifyType]), sizeof(hccl::MemMsg)));

    data += sizeof(hccl::MemMsg);
    size -= sizeof(hccl::MemMsg);

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ExchangeCapability()
{
    if (remoteEp_.loc.locType != ENDPOINT_LOC_TYPE_DEVICE) {
        isHybridMode_ = false;
        return HCCL_SUCCESS;
    }
    RoCECapability localCap{};
    localCap.InitDefaults();
    localCap.nicDeploy = NICDeployment::NIC_DEPLOYMENT_HOST;
    localCap.commStack = CommStackType::COMM_STACK_HOST_CPU_ROCE;
    CHK_PRT_RET(
        !socket_->Send(&localCap, sizeof(localCap)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Send capability failed", __func__), HCCL_E_NETWORK);

    RoCECapability recvCap{};
    CHK_PRT_RET(
        !socket_->Recv(&recvCap, sizeof(recvCap)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] Recv capability failed", __func__), HCCL_E_NETWORK);
    CHK_PRT_RET(
        !remoteCap_.Deserialize(ReinterpretAs<uint8_t*>(&recvCap), sizeof(recvCap)) || !remoteCap_.Validate(),
        HCCL_ERROR("[HostCpuRoceChannel::%s] invalid peer capability", __func__), HCCL_E_PARA);
    CHK_PRT_RET(
        !remoteCap_.SupportsHybrid() || remoteCap_.commStack != CommStackType::COMM_STACK_TRANSPORT_IBVERBS
            || remoteCap_.nicDeploy != NICDeployment::NIC_DEPLOYMENT_DEVICE,
        HCCL_ERROR("[HostCpuRoceChannel::%s] peer lacks Host/Device Hybrid support", __func__), HCCL_E_NOT_SUPPORT);
    CHK_PRT_RET(
        connections_.size() != 1U,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] Hybrid requires exactly one QP, actual[%zu]", __func__, connections_.size()),
        HCCL_E_NOT_SUPPORT);
    isHybridMode_ = true;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::RegisterUserMemHybird()
{
    constexpr const char* COMPLETION_TAG = "_hixl_builtin_host_trans_flag";
    HCCL_INFO("[HybridHost][stage=RegisterUserMem] begin, registeredMrCount=%zu", localRmaBuffers_.size());
    CHK_PRT_RET(
        localRmaBuffers_.size() != 2U,
        HCCL_ERROR("[HostCpuRoceChannel::%s] exactly payload and completion MRs are required", __func__), HCCL_E_PARA);
    Hccl::LocalRdmaRmaBuffer* payload = nullptr;
    Hccl::LocalRdmaRmaBuffer* completion = nullptr;
    for (auto* buffer : localRmaBuffers_) {
        CHK_PTR_NULL(buffer);
        const Hccl::Buffer* desc = buffer->GetBuf();
        CHK_PTR_NULL(desc);
        if (desc->GetMemInfo() != COMPLETION_TAG) {
            CHK_PRT_RET(
                payload != nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] multiple payload MRs found", __func__),
                HCCL_E_PARA);
            payload = buffer;
            continue;
        }
        CHK_PRT_RET(
            completion != nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] multiple completion MRs found", __func__),
            HCCL_E_PARA);
        completion = buffer;
    }
    CHK_PRT_RET(
        payload == nullptr || completion == nullptr || completion->GetSize() < HYBRID_COMPLETION_SIZE,
        HCCL_ERROR("[HostCpuRoceChannel::%s] valid payload and tagged completion MRs are required", __func__),
        HCCL_E_PARA);
    std::array<hccl::MemMsg, 2U> mems{};
    const std::array<Hccl::LocalRdmaRmaBuffer*, 2U> buffers{payload, completion};
    for (size_t i = 0U; i < buffers.size(); ++i) {
        mems[i].addr = ReinterpretAs<void*>(buffers[i]->GetAddr());
        mems[i].lkey = buffers[i]->GetLkey();
        mems[i].memType = i == 0U ? hccl::USER_INPUT_MEM : hccl::USER_OUTPUT_MEM;
        mems[i].len = i == 0U ? buffers[i]->GetSize() : HYBRID_COMPLETION_SIZE;
        mems[i].notifyId = INVALID_DPU_NOTIFY_ID;
    }
    const HcclResult ret = ClassifyHybridMemoryPair(
        mems[0], mems[1], localMemMsg_[hccl::USER_INPUT_MEM], localMemMsg_[hccl::USER_OUTPUT_MEM]);
    if (ret == HCCL_SUCCESS) {
        HCCL_INFO("[HybridHost][stage=RegisterUserMem] complete");
    }
    return ret;
}

HcclResult HostCpuRoceChannel::BuildExchangeDataLengthHybird()
{
    exchangeDataTotalSize_ = HYBRID_EXCHANGE_BODY_SIZE;
    return HCCL_SUCCESS;
}

constexpr u32 DATA_NOTIFY_ID = 1;
constexpr u32 ACK_NOTIFY_ID = 0;
HcclResult HostCpuRoceChannel::BuildExchangeDataHybird()
{
    HCCL_INFO("[HybridHost][stage=BuildExchangeData] begin");
    CHK_RET(BuildExchangeDataLengthHybird());
    HCCL_INFO("[HybridHost][stage=BuildExchangeData] bodySize=%zu", exchangeDataTotalSize_);
    HCCL_INFO("[HybridHost][stage=CreateNotifySrc] begin");
    CHK_RET(CreateNotifyValueBufferHybird());
    HCCL_INFO("[HybridHost][stage=CreateNotifySrc] complete");
    HCCL_INFO("[HybridHost][stage=CreateDataNotify] begin");
    CHK_RET(CreateNotifyHybird(hccl::DATA_NOTIFY_MEM, DATA_NOTIFY_ID));
    HCCL_INFO("[HybridHost][stage=CreateDataNotify] complete");
    HCCL_INFO("[HybridHost][stage=CreateAckNotify] begin");
    CHK_RET(CreateNotifyHybird(hccl::ACK_NOTIFY_MEM, ACK_NOTIFY_ID));
    HCCL_INFO("[HybridHost][stage=CreateAckNotify] complete");
    std::array<RoceMemDetails, 2U> mems{};
    const std::array<hccl::MemType, 2U> memTypes{hccl::USER_INPUT_MEM, hccl::USER_OUTPUT_MEM};
    for (size_t i = 0U; i < mems.size(); ++i) {
        const auto& mem = localMemMsg_[memTypes[i]];
        mems[i].addr = ReinterpretAs<u64>(mem.addr);
        mems[i].devAddr = mems[i].addr;
        mems[i].size = mem.len;
        mems[i].key = mem.lkey;
    }
    HCCL_INFO("[HybridHost][stage=BuildHybridExchange] begin");
    const HcclResult ret = BuildHybridExchange(
        1U, localMemMsg_[hccl::DATA_NOTIFY_MEM], localMemMsg_[hccl::NOTIFY_SRC_MEM], 0U, mems[0], mems[1],
        exchangeDataForSend_);
    if (ret == HCCL_SUCCESS) {
        HCCL_INFO("[HybridHost][stage=BuildExchangeData] complete, bodySize=%zu", exchangeDataForSend_.size());
    }
    return ret;
}

HcclResult HostCpuRoceChannel::GetRemoteAddrHybird(hccl::MemType memType, u8*& data, u64& size)
{
    CHK_SAFETY_FUNC_RET(
        memcpy_s(&remoteMemMsg_[static_cast<u32>(memType)], sizeof(hccl::MemMsg), data, sizeof(hccl::MemMsg)));
    data += sizeof(hccl::MemMsg);
    size -= sizeof(hccl::MemMsg);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ParseRecvExchangeDataHybird()
{
    hccl::MemMsg payload{};
    hccl::MemMsg completion{};
    uint8_t atomicWrite = 0U;
    CHK_RET(ParseHybridExchange(
        exchangeDataForRecv_.data(), exchangeDataForRecv_.size(), remoteMemMsg_[hccl::DATA_NOTIFY_MEM],
        remoteMemMsg_[hccl::NOTIFY_SRC_MEM], atomicWrite, payload, completion));
    CHK_PRT_RET(
        atomicWrite != 0U, HCCL_ERROR("[HostCpuRoceChannel::%s] atomic write is not supported", __func__),
        HCCL_E_NOT_SUPPORT);
    const std::array<hccl::MemMsg, 2U> mems{payload, completion};
    std::array<std::unique_ptr<Hccl::RemoteRdmaRmaBuffer>, 2U> buffers{};
    for (size_t i = 0U; i < mems.size(); ++i) {
        Hccl::ExchangeRdmaBufferDto dto(
            ReinterpretAs<u64>(mems[i].addr), mems[i].len, mems[i].lkey, i == 0U ? "HcclBuffer" : "HixlCompletion");
        EXCEPTION_CATCH(
            buffers[i] = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle_, dto), return HCCL_E_INTERNAL);
    }
    rmtRmaBuffers_.clear();
    rmtRmaBuffers_.push_back(std::move(buffers[0]));
    rmtRmaBuffers_.push_back(std::move(buffers[1]));
    return HCCL_SUCCESS;
}

constexpr u32 GET_QP_SLEEP_TIME = 1000;
HcclResult HostCpuRoceChannel::ConnectSingleQpHybrid(std::function<bool()> needStop)
{
    CHK_PRT_RET(
        connections_.size() != 1U,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] Hybrid requires exactly one QP, actual[%zu]", __func__, connections_.size()),
        HCCL_E_NOT_SUPPORT);
    auto qpInfo = connections_[0]->GetQpInfo();
    bool hasSocket = (socket_ != nullptr);
    if (!hasSocket) {
        CHK_RET(SocketMgr::GetInstance(devicePhyId_).GetSocket(*socketConfig_, socket_));
    }
    const auto fdHandle = socket_->GetFdHandle();
    const auto connectStartTime = std::chrono::steady_clock::now();
    HCCL_INFO("[HybridQp][stage=ConnectAsync] begin, qpHandle[%p], fdHandle[%p].", qpInfo.qpHandle, fdHandle);
    const HcclResult connectRet = HrtRaQpConnectAsync(qpInfo.qpHandle, fdHandle, needStop);
    const auto connectElapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - connectStartTime)
              .count();
    HCCL_INFO(
        "[HybridQp][stage=ConnectAsync] end, qpHandle[%p], fdHandle[%p], ret[%d], elapsedMs[%lld].", qpInfo.qpHandle,
        fdHandle, connectRet, static_cast<long long>(connectElapsedMs));
    CHK_RET(connectRet);

    // 查询QP建链是否成功
    s32 qpStatus = 0;
    s32 raRet = 0;
    constexpr uint32_t timeoutSec = 120;
    constexpr auto timeout = std::chrono::seconds(timeoutSec);
    auto startTime = std::chrono::steady_clock::now();
    auto lastStatusLogTime = startTime - std::chrono::seconds(10);
    HCCL_INFO("[HybridQp][stage=QpStatus] waiting, qpHandle[%p], timeoutSec[%u].", qpInfo.qpHandle, timeoutSec);
    while (true) {
        CHK_PRT_RET(needStop(), HCCL_ERROR("Terminating operation due to external request"), HCCL_E_INTERNAL);

        if ((std::chrono::steady_clock::now() - startTime) >= timeout) {
            HCCL_ERROR(
                "[HybridQp][stage=QpStatus] timeout, timeoutSec[%u], raRet[%d], qpStatus[%d], index[0], "
                "qpHandle[%p].",
                timeoutSec, raRet, qpStatus, qpInfo.qpHandle);
            if (!hasSocket) {
                SocketMgr::GetInstance(devicePhyId_).PutSocket(socketConfig_, socket_);
            }
            return HCCL_E_TIMEOUT;
        }
        raRet = hrtGetRaQpStatus(qpInfo.qpHandle, &qpStatus);
        const auto now = std::chrono::steady_clock::now();
        if ((raRet == 0) && (qpStatus == 1)) { // 为1时，qp 建链成功
            HCCL_INFO(
                "[HybridQp][stage=QpStatus] ready, qpHandle[%p], index[0], elapsedMs[%lld].", qpInfo.qpHandle,
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()));
            break;
        }
        if (now - lastStatusLogTime >= std::chrono::seconds(10)) {
            HCCL_WARNING(
                "[HybridQp][stage=QpStatus] pending, qpHandle[%p], index[0], raRet[%d], qpStatus[%d].", qpInfo.qpHandle,
                raRet, qpStatus);
            lastStatusLogTime = now;
        }
        SaluSleep(GET_QP_SLEEP_TIME);
    }
    if (!hasSocket) {
        SocketMgr::GetInstance(devicePhyId_).PutSocket(socketConfig_, socket_);
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ExchangeDataHybird()
{
    HCCL_INFO("[HybridHost][stage=RegisterUserMem] enter");
    CHK_RET(RegisterUserMemHybird());
    HCCL_INFO("[HybridHost][stage=RegisterUserMem] return success");
    HCCL_INFO("[HybridHost][stage=BuildExchangeData] enter");
    CHK_RET(BuildExchangeDataHybird());
    HCCL_INFO("[HybridHost][stage=BuildExchangeData] return success");
    HybridExchangeHeader header{
        HYBRID_EXCHANGE_MAGIC, HYBRID_EXCHANGE_VERSION, sizeof(HybridExchangeHeader),
        static_cast<uint32_t>(exchangeDataForSend_.size()), 0U};
    HCCL_INFO("[HybridHost][stage=SendHeader] begin, len=%zu", sizeof(header));
    CHK_PRT_RET(
        !socket_->Send(&header, sizeof(header)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] send exchange header failed", __func__), HCCL_E_NETWORK);
    HCCL_INFO("[HybridHost][stage=SendHeader] complete, len=%zu", sizeof(header));
    HybridExchangeHeader remoteHeader{};
    HCCL_INFO("[HybridHost][stage=RecvHeader] begin, len=%zu", sizeof(remoteHeader));
    CHK_PRT_RET(
        !socket_->Recv(&remoteHeader, sizeof(remoteHeader)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] receive exchange header failed", __func__), HCCL_E_NETWORK);
    HCCL_INFO("[HybridHost][stage=RecvHeader] complete, len=%zu", sizeof(remoteHeader));
    CHK_PRT_RET(
        !ParseHybridExchangeHeader(ReinterpretAs<uint8_t*>(&remoteHeader), sizeof(remoteHeader)),
        HCCL_ERROR("[HostCpuRoceChannel::%s] invalid remote exchange header", __func__), HCCL_E_PARA);
    HCCL_INFO("[HybridHost][stage=SendBody] begin, len=%zu", exchangeDataForSend_.size());
    CHK_PRT_RET(
        !socket_->Send(exchangeDataForSend_.data(), exchangeDataForSend_.size()),
        HCCL_ERROR("[HostCpuRoceChannel::%s] send exchange body failed", __func__), HCCL_E_NETWORK);
    HCCL_INFO("[HybridHost][stage=SendBody] complete, len=%zu", exchangeDataForSend_.size());
    exchangeDataForRecv_.resize(remoteHeader.bodySize);
    HCCL_INFO("[HybridHost][stage=RecvBody] begin, len=%zu", exchangeDataForRecv_.size());
    CHK_PRT_RET(
        !socket_->Recv(exchangeDataForRecv_.data(), exchangeDataForRecv_.size()),
        HCCL_ERROR("[HostCpuRoceChannel::%s] receive exchange body failed", __func__), HCCL_E_NETWORK);
    HCCL_INFO("[HybridHost][stage=RecvBody] complete, len=%zu", exchangeDataForRecv_.size());
    CHK_RET(ParseRecvExchangeDataHybird());
    HCCL_INFO("[HybridHost][stage=ParseRecvExchangeData] complete");
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::WriteWithNotifyHybrid(void* dst, const void* src, uint64_t len, uint32_t remoteNotifyIdx)
{
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);
    CHK_PRT_RET(GetQpInfos().empty(), HCCL_ERROR("[Hybrid] QP list is empty"), HCCL_E_ROCE_CONNECT);
    CHK_RET(Write(dst, src, len));
    return NotifyRecord(remoteNotifyIdx);
}

HcclResult HostCpuRoceChannel::NotifyWaitHybrid(uint32_t localNotifyIdx, uint32_t timeout)
{
    HCCL_INFO("[Hybrid] NotifyWaitHybrid start, idx=%u", localNotifyIdx);

    hccl::MemType type = NotifyIdToMemtypeHybird(localNotifyIdx);
    CHK_PRT_RET(
        localNotifyIdx > 1U || localMemMsg_[type].addr == nullptr || localMemMsg_[type].len < sizeof(uint32_t)
            || hybridNotifyValues_[type] == nullptr,
        HCCL_ERROR("[HostCpuRoceChannel::%s] invalid local notify index[%u]", __func__, localNotifyIdx), HCCL_E_PARA);

    // 使用配置的超时时间和轮询间隔（timeOut单位为秒，默认30s）
    uint32_t pollTimeout = (timeout == 0) ? DEFAULT_NOTIFY_WAIT_TIMEOUT_S : timeout;
    uint32_t pollInterval = 1;

    std::atomic<uint32_t>* notifyAddr = hybridNotifyValues_[type].get();
    const uint64_t expectedValue = 1;

    auto startTime = std::chrono::steady_clock::now();
    auto waitTime = std::chrono::seconds(pollTimeout);

    while (true) {
        // 使用原子操作读取，确保内存可见性
        if (notifyAddr->load(std::memory_order_acquire) == expectedValue) {
            // 读取成功后清零，为下一次通知做准备
            notifyAddr->store(0, std::memory_order_release);
            HCCL_INFO("[Hybrid] NotifyWaitHybrid success");
            return HCCL_SUCCESS;
        }

        // 检查超时
        if ((std::chrono::steady_clock::now() - startTime) >= waitTime) {
            HCCL_ERROR("[Hybrid] NotifyWaitHybrid timeout, notify idx:%d", localNotifyIdx);
            return HCCL_E_TIMEOUT;
        }

        SaluSleep(pollInterval);
    }
}

} // namespace hcomm

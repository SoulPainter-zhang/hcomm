/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dlra_function.h"

#include <link.h>
#include <string>
#include <map>
#include "hccl_dl.h"
#include "log.h"

namespace hccl {
namespace {
void* HcclDlsymWithLog(void* handle, const char* symbolName)
{
    (void)dlerror();
    void* symbol = HcclDlsym(handle, symbolName);
    const char* error = dlerror();
    if (error != nullptr) {
        HCCL_WARNING("[DlRaFunction] resolve symbol [%s] failed: %s", symbolName, error);
        return nullptr;
    }
    return symbol;
}
} // namespace

std::atomic<unsigned> DlRaFunction::Init::initCount(0);
DlRaFunction* DlRaFunction::hcclDlRaFunction = nullptr;

DlRaFunction::Init::Init()
{
    if (initCount.fetch_add(1) == 0) {
        DlRaFunction::hcclDlRaFunction = new (std::nothrow) DlRaFunction;
        CHK_PRT_CONT(
            DlRaFunction::hcclDlRaFunction == nullptr, HCCL_ERROR("[DlRaFunction][Init] hcclDlRaFunction new failed"));
    }
}

DlRaFunction::Init::~Init()
{
    if (initCount.fetch_sub(1) == 0) {
        if (DlRaFunction::GetInstance().handle_ != nullptr) {
            (void)HcclDlclose(DlRaFunction::GetInstance().handle_);
            DlRaFunction::GetInstance().handle_ = nullptr;
        }
        delete DlRaFunction::hcclDlRaFunction;
    }
}

DlRaFunction& DlRaFunction::GetInstance() { return *hcclDlRaFunction; }

DlRaFunction::DlRaFunction() : handle_(nullptr) {}

DlRaFunction::~DlRaFunction() {}

HcclResult DlRaFunction::DlRaFunctionRdmaInit()
{
    dlRaGetQpDepth = (int (*)(RdmaHandle, unsigned int*, unsigned int*))HcclDlsymWithLog(handle_, "RaGetTsqpDepth");
    CHK_SMART_PTR_NULL(dlRaGetQpDepth);
    dlRaSetQpDepth = (int (*)(RdmaHandle, unsigned int, unsigned int*))HcclDlsymWithLog(handle_, "RaSetTsqpDepth");
    CHK_SMART_PTR_NULL(dlRaSetQpDepth);
    dlRaQpCreate = (int (*)(RdmaHandle, int, int, QpHandle*))HcclDlsymWithLog(handle_, "RaQpCreate");
    CHK_SMART_PTR_NULL(dlRaQpCreate);
    dlRaQpDestroy = (int (*)(QpHandle))HcclDlsymWithLog(handle_, "RaQpDestroy");
    CHK_SMART_PTR_NULL(dlRaQpDestroy);
    dlRaQpDestroyWithoutCQ = (int (*)(QpHandle))HcclDlsymWithLog(handle_, "RaQpDestroyWithoutCQ");
    CHK_SMART_PTR_NULL(dlRaQpDestroyWithoutCQ);
    dlRaGetQpContext = (int (*)(void*, void**, void**, void**))HcclDlsymWithLog(handle_, "RaGetQpContext");
    CHK_SMART_PTR_NULL(dlRaGetQpContext);
    dlRaQpConnectAsync = (int (*)(QpHandle, const SocketHandle))HcclDlsymWithLog(handle_, "RaQpConnectAsync");
    if (dlRaQpConnectAsync == nullptr) {
        void* fallbackHandle = HcclDlopen("libra.so", RTLD_NOW | RTLD_GLOBAL);
        if (fallbackHandle != nullptr) {
            dlRaQpConnectAsync
                = (int (*)(QpHandle, const SocketHandle))HcclDlsymWithLog(fallbackHandle, "RaQpConnectAsync");
        }
    }
    CHK_SMART_PTR_NULL(dlRaQpConnectAsync);
    dlRaGetQpStatus = (int (*)(QpHandle, int*))HcclDlsymWithLog(handle_, "RaGetQpStatus");
    if (dlRaGetQpStatus == nullptr) {
        void* fallbackHandle = HcclDlopen("libra.so", RTLD_NOW | RTLD_GLOBAL);
        if (fallbackHandle != nullptr) {
            dlRaGetQpStatus = (int (*)(QpHandle, int*))HcclDlsymWithLog(fallbackHandle, "RaGetQpStatus");
        }
    }
    CHK_SMART_PTR_NULL(dlRaGetQpStatus);
    dlRaMrDereg = (int (*)(QpHandle, struct MrInfoT*))HcclDlsymWithLog(handle_, "RaMrDereg");
    CHK_SMART_PTR_NULL(dlRaMrDereg);
    dlRaMrReg = (int (*)(QpHandle, struct MrInfoT*))HcclDlsymWithLog(handle_, "RaMrReg");
    CHK_SMART_PTR_NULL(dlRaMrReg);
    dlRaGetNotifyMrInfo = (int (*)(RdmaHandle, struct MrInfoT*))HcclDlsymWithLog(handle_, "RaGetNotifyMrInfo");
    CHK_SMART_PTR_NULL(dlRaGetNotifyMrInfo);
    dlRaRdmaDeInit = (int (*)(RdmaHandle, u32))HcclDlsymWithLog(handle_, "RaRdevDeinit");
    CHK_SMART_PTR_NULL(dlRaRdmaDeInit);
    dlRaRdmaInitWithAttr = (int (*)(struct RdevInitInfo, struct rdev, RdmaHandle*))HcclDlsymWithLog(handle_, "RaRdevInitV2");
    CHK_SMART_PTR_NULL(dlRaRdmaInitWithAttr);
    dlRaRdmaInitWithBackupAttr = (int (*)(struct RdevInitInfo*, struct rdev*, struct rdev*, RdmaHandle*))HcclDlsym(
        handle_, "RaRdevInitWithBackup");
    CHK_SMART_PTR_NULL(dlRaRdmaInitWithBackupAttr);
    dlRaRdmaGetHandle = (int (*)(unsigned int, RdmaHandle*))HcclDlsymWithLog(handle_, "RaRdevGetHandle");
    dlRaRdmaInit = (int (*)(int, u32, struct rdev, RdmaHandle*))HcclDlsymWithLog(handle_, "RaRdevInit");
    CHK_SMART_PTR_NULL(dlRaRdmaInit);
    dlRaSendWr = (int (*)(QpHandle, struct SendWr*, struct SendWrRsp*))HcclDlsymWithLog(handle_, "RaSendWr");
    CHK_SMART_PTR_NULL(dlRaSendWr);
    dlRaSendWrV2 = (int (*)(QpHandle, struct SendWrV2*, struct SendWrRsp*))HcclDlsymWithLog(handle_, "RaSendWrV2");
    CHK_SMART_PTR_NULL(dlRaSendWrV2);
    dlRaSendWrVerbs = (int (*)(QpHandle, struct SendWrVerbs*, struct SendWrRsp*))HcclDlsymWithLog(handle_, "RaSendWrVerbs");
    CHK_SMART_PTR_NULL(dlRaSendWrVerbs);
    dlRaRecvWrVerbs = (int (*)(QpHandle, struct RecvWrVerbs*))HcclDlsymWithLog(handle_, "RaRecvWrVerbs");
    CHK_SMART_PTR_NULL(dlRaRecvWrVerbs);
    dlRaPollCq = (int (*)(QpHandle, bool, unsigned int, void*))HcclDlsymWithLog(handle_, "RaPollCq");
    CHK_SMART_PTR_NULL(dlRaPollCq);
    dlRaPollTypicalCq = (int (*)(void*, unsigned int, void*))HcclDlsymWithLog(handle_, "RaPollTypicalCq");
    CHK_SMART_PTR_NULL(dlRaPollTypicalCq);
    dlRaSendWrlist = (int (*)(
        QpHandle handle, struct SendWrlistData wr[], struct SendWrRsp op_rsp[], unsigned int sendNum,
        unsigned int* completeNum))HcclDlsymWithLog(handle_, "RaSendWrlist");
    if (dlRaSendWrlist == nullptr) {
        HCCL_WARNING("dlRaSendWrlist is nullptr, can not use RaSendWrlist");
    }
    dlRaSendWrlistExt = (int (*)(
        QpHandle handle, struct SendWrlistDataExt wr[], struct SendWrRsp op_rsp[], unsigned int sendNum,
        unsigned int* completeNum))HcclDlsymWithLog(handle_, "RaSendWrlistExt");
    if (dlRaSendWrlistExt == nullptr) {
        HCCL_WARNING("dlRaSendWrlistExt is nullptr, can not use ra_send_wrlist_ext");
    }
    dlRaSendNormalWrlist = (int (*)(
        QpHandle handle, struct WrInfo wr[], struct SendWrRsp opRsp[], unsigned int sendNum,
        unsigned int* completeNum))HcclDlsymWithLog(handle_, "RaSendNormalWrlist");
    CHK_SMART_PTR_NULL(dlRaSendNormalWrlist);
    dlRaRegGlobalMr
        = (int (*)(const RdmaHandle, struct MrInfoT* info, MrHandle* mrHandle))HcclDlsymWithLog(handle_, "RaRegisterMr");
    CHK_SMART_PTR_NULL(dlRaRegGlobalMr);
    dlRaDeRegGlobalMr = (int (*)(const RdmaHandle, MrHandle mrHandle))HcclDlsymWithLog(handle_, "RaDeregisterMr");
    CHK_SMART_PTR_NULL(dlRaDeRegGlobalMr);
    dlRaCreateCq = (int (*)(RdmaHandle, struct CqAttr*))HcclDlsymWithLog(handle_, "RaCqCreate");
    CHK_SMART_PTR_NULL(dlRaCreateCq);
    dlRaDestroyCq = (int (*)(RdmaHandle, struct CqAttr*))HcclDlsymWithLog(handle_, "RaCqDestroy");
    CHK_SMART_PTR_NULL(dlRaDestroyCq);
    dlRaNormalQpCreate
        = (int (*)(RdmaHandle, struct ibv_qp_init_attr*, void**, void**))HcclDlsymWithLog(handle_, "RaNormalQpCreate");
    CHK_SMART_PTR_NULL(dlRaNormalQpCreate);
    dlRaNormalQpDestroy = (int (*)(QpHandle))HcclDlsymWithLog(handle_, "RaNormalQpDestroy");
    CHK_SMART_PTR_NULL(dlRaNormalQpDestroy);
    dlRaSetQpAttrQos = (int (*)(QpHandle, struct QosAttr*))HcclDlsymWithLog(handle_, "RaSetQpAttrQos");
    CHK_SMART_PTR_NULL(dlRaSetQpAttrQos);
    dlRaSetQpAttrTimeOut = (int (*)(QpHandle, u32*))HcclDlsymWithLog(handle_, "RaSetQpAttrTimeout");
    CHK_SMART_PTR_NULL(dlRaSetQpAttrTimeOut);
    dlRaSetQpAttrRetryCnt = (int (*)(QpHandle, u32*))HcclDlsymWithLog(handle_, "RaSetQpAttrRetryCnt");
    CHK_SMART_PTR_NULL(dlRaSetQpAttrRetryCnt);
    dlRaCreateCompChannel = (int (*)(const void*, void**))HcclDlsymWithLog(handle_, "RaCreateCompChannel");
    CHK_SMART_PTR_NULL(dlRaCreateCompChannel);
    dlRaDestroyCompChannel = (int (*)(const void*, void*))HcclDlsymWithLog(handle_, "RaDestroyCompChannel");
    CHK_SMART_PTR_NULL(dlRaDestroyCompChannel);
    dlRaGetCqeErrInfo = (int (*)(unsigned int phyId, struct CqeErrInfo*))HcclDlsymWithLog(handle_, "RaGetCqeErrInfo");
    CHK_SMART_PTR_NULL(dlRaGetCqeErrInfo);
    dlRaGetCqeErrInfoList
        = (int (*)(RdmaHandle, struct CqeErrInfo*, u32*))HcclDlsymWithLog(handle_, "RaRdevGetCqeErrInfoList");
    CHK_SMART_PTR_NULL(dlRaGetCqeErrInfoList);
    dlRaGetQpAttr = (int (*)(QpHandle, struct QpAttr*))HcclDlsymWithLog(handle_, "RaGetQpAttr");
    CHK_SMART_PTR_NULL(dlRaGetQpAttr);
    dlRaCreateSrq = (int (*)(const void*, struct SrqAttr*))HcclDlsymWithLog(handle_, "RaCreateSrq");
    CHK_SMART_PTR_NULL(dlRaCreateSrq);
    dlRaDestroyeSrq = (int (*)(const void*, struct SrqAttr*))HcclDlsymWithLog(handle_, "RaDestroySrq");
    CHK_SMART_PTR_NULL(dlRaDestroyeSrq);
    dlRaQpCreateWithAttrs
        = (int (*)(RdmaHandle, struct QpExtAttrs*, QpHandle*))HcclDlsymWithLog(handle_, "RaQpCreateWithAttrs");
    CHK_SMART_PTR_NULL(dlRaQpCreateWithAttrs);
    dlRaTypicalQpCreate
        = (int (*)(RdmaHandle, int, int, struct TypicalQp*, QpHandle*))HcclDlsymWithLog(handle_, "RaTypicalQpCreate");
    CHK_SMART_PTR_NULL(dlRaTypicalQpCreate);
    dlRaTypicalQpModify
        = (int (*)(QpHandle, struct TypicalQp*, struct TypicalQp*))HcclDlsymWithLog(handle_, "RaTypicalQpModify");
    CHK_SMART_PTR_NULL(dlRaTypicalQpModify);
    dlRaTypicalSendWr = (int (*)(QpHandle, struct SendWr*, struct SendWrRsp*))HcclDlsymWithLog(handle_, "RaTypicalSendWr");
    CHK_SMART_PTR_NULL(dlRaTypicalSendWr);
    dlRaTypicalCqCreate
        = (int (*)(RdmaHandle, unsigned int, unsigned int*, void**))HcclDlsymWithLog(handle_, "RaTypicalCqCreate");
    CHK_SMART_PTR_NULL(dlRaTypicalCqCreate);
    dlRaTypicalCqDestroy = (int (*)(RdmaHandle, unsigned int, void*))HcclDlsymWithLog(handle_, "RaTypicalCqDestroy");
    CHK_SMART_PTR_NULL(dlRaTypicalCqDestroy);
    dlRaQpCreateWithCQWithAttrs
        = (int (*)(RdmaHandle, struct QpExtAttrs*, unsigned int, unsigned int, QpHandle*))HcclDlsym(
            handle_, "RaQpCreateWithCQWithAttrs");
    CHK_SMART_PTR_NULL(dlRaQpCreateWithCQWithAttrs);
    dlRaAiQpCreate
        = (int (*)(RdmaHandle, struct QpExtAttrs*, struct AiQpInfo*, QpHandle*))HcclDlsymWithLog(handle_, "RaAiQpCreate");
    CHK_SMART_PTR_NULL(dlRaAiQpCreate);
    dlRaRecvWrlist
        = (int (*)(QpHandle handle, struct RecvWrlistData* wr, unsigned int recvNum, unsigned int* completeNum))
            HcclDlsymWithLog(handle_, "RaRecvWrlist");
    if (dlRaRecvWrlist == nullptr) {
        HCCL_WARNING("dlRaRecvWrlist is nullptr, can not use ra_recv_wrlist");
    }
    dlRaGetRdmaLiteStatus = (int (*)(RdmaHandle, int*))HcclDlsymWithLog(handle_, "RaRdevGetSupportLite");
    CHK_SMART_PTR_NULL(dlRaGetRdmaLiteStatus);

    dlRaQpBatchModify = (int (*)(RdmaHandle rdmaHandle, void** qpHandle, unsigned int num, int expectStatus))HcclDlsym(
        handle_, "RaQpBatchModify");
    if (dlRaQpBatchModify == nullptr) {
        HCCL_ERROR("dlRaQpBatchModify is nullptr, can not use ra_qp_batch_modify");
    }
    CHK_SMART_PTR_NULL(dlRaQpBatchModify);

    dlRaPingInit = (int (*)(struct PingInitAttr*, struct PingInitInfo*, void**))HcclDlsymWithLog(handle_, "RaPingInit");
    if (dlRaPingInit == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingInit, please check!");
    }
    dlRaPingDeinit = (int (*)(void*))HcclDlsymWithLog(handle_, "RaPingDeinit");
    if (dlRaPingDeinit == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingDeinit, please check!");
    }
    dlRaPingTargetAdd = (int (*)(void*, struct PingTargetInfo target[], uint32_t))HcclDlsymWithLog(handle_, "RaPingTargetAdd");
    if (dlRaPingTargetAdd == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingTargetAdd, please check!");
    }
    dlRaPingTargetDel
        = (int (*)(void*, struct PingTargetCommInfo target[], uint32_t))HcclDlsymWithLog(handle_, "RaPingTargetDel");
    if (dlRaPingTargetDel == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingTargetDel, please check!");
    }
    dlRaPingTaskStart = (int (*)(void*, struct PingTaskAttr*))HcclDlsymWithLog(handle_, "RaPingTaskStart");
    if (dlRaPingTaskStart == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingTaskStart, please check!");
    }
    dlRaPingTaskStop = (int (*)(void*))HcclDlsymWithLog(handle_, "RaPingTaskStop");
    if (dlRaPingTaskStop == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingTaskStop, please check!");
    }
    dlRaPingGetResults
        = (int (*)(void*, struct PingTargetResult target[], uint32_t*))HcclDlsymWithLog(handle_, "RaPingGetResults");
    if (dlRaPingGetResults == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaPingGetResults, please check!");
    }

    dlRaIsFirstUsed = (int (*)(int))HcclDlsymWithLog(handle_, "RaIsFirstUsed");
    CHK_SMART_PTR_NULL(dlRaIsFirstUsed);

    dlRaIsLastUsed = (int (*)(int))HcclDlsymWithLog(handle_, "RaIsLastUsed");
    CHK_SMART_PTR_NULL(dlRaIsLastUsed);

    dlRaRdevGetPortStatus = (int (*)(RdmaHandle, enum PortStatus*))HcclDlsymWithLog(handle_, "RaRdevGetPortStatus");
    CHK_SMART_PTR_NULL(dlRaRdevGetPortStatus);

    dlRaRemapMr = (int (*)(RdmaHandle, struct MemRemapInfo info[], unsigned int num))HcclDlsymWithLog(handle_, "RaRemapMr");
    if (dlRaRemapMr == nullptr) {
        HCCL_WARNING("Current package doesn't have dlRaRemapMr, please check!");
    }

    dlH2DTlvInit = (int (*)(struct TlvInitInfo*, uint32_t*, void**))HcclDlsymWithLog(handle_, "RaTlvInit");
    if (dlH2DTlvInit == nullptr) {
        HCCL_WARNING("Current package doesn't have dlH2DTlvInit, please check!");
    }
    dlH2DTlvDeinit = (int (*)(void*))HcclDlsymWithLog(handle_, "RaTlvDeinit");
    if (dlH2DTlvDeinit == nullptr) {
        HCCL_WARNING("Current package doesn't have dlH2DTlvDeinit, please check!");
    }
    dlH2DTlvRequest
        = (int (*)(void*, unsigned int, struct TlvMsg[], struct TlvMsg[]))HcclDlsymWithLog(handle_, "RaTlvRequest");
    if (dlH2DTlvRequest == nullptr) {
        HCCL_WARNING("Current package doesn't have H2DTlvRequest, please check!");
    }
    return HCCL_SUCCESS;
}

HcclResult DlRaFunction::DlRaFunctionSocketInit()
{
    dlRaGetNotifyBaseAddr
        = (int (*)(RdmaHandle, unsigned long long*, unsigned long long*))HcclDlsymWithLog(handle_, "RaGetNotifyBaseAddr");
    CHK_SMART_PTR_NULL(dlRaGetNotifyBaseAddr);
    dlRaGetSockets
        = (int (*)(unsigned int, struct SocketInfoT[], unsigned int, unsigned int*))HcclDlsymWithLog(handle_, "RaGetSockets");
    CHK_SMART_PTR_NULL(dlRaGetSockets);
    dlRaSocketBatchClose = (int (*)(struct SocketCloseInfoT[], unsigned int))HcclDlsymWithLog(handle_, "RaSocketBatchClose");
    CHK_SMART_PTR_NULL(dlRaSocketBatchClose);
    dlRaSocketBatchConnect
        = (int (*)(struct SocketConnectInfoT[], unsigned int num))HcclDlsymWithLog(handle_, "RaSocketBatchConnect");
    CHK_SMART_PTR_NULL(dlRaSocketBatchConnect);
    dlRaSocketBatchAbort
        = (int (*)(struct SocketConnectInfoT[], unsigned int num))HcclDlsymWithLog(handle_, "RaSocketBatchAbort");
    CHK_SMART_PTR_NULL(dlRaSocketBatchAbort);
    dlRaSocketDeInit = (int (*)(SocketHandle))HcclDlsymWithLog(handle_, "RaSocketDeinit");
    CHK_SMART_PTR_NULL(dlRaSocketDeInit);
    dlRaSocketInit = (int (*)(int, struct rdev, SocketHandle*))HcclDlsymWithLog(handle_, "RaSocketInit");
    CHK_SMART_PTR_NULL(dlRaSocketInit);
    dlRaSocketInitV1 = (int (*)(int, struct SocketInitInfoT, SocketHandle*))HcclDlsymWithLog(handle_, "RaSocketInitV1");
    CHK_SMART_PTR_NULL(dlRaSocketInitV1);
    dlRaSocketListenStart
        = (int (*)(struct SocketListenInfoT[], unsigned int))HcclDlsymWithLog(handle_, "RaSocketListenStart");
    CHK_SMART_PTR_NULL(dlRaSocketListenStart);
    dlRaSocketAcceptCreditAdd = (int (*)(struct SocketListenInfoT[], unsigned int, unsigned int))HcclDlsym(
        handle_, "RaSocketAcceptCreditAdd");
    CHK_SMART_PTR_NULL(dlRaSocketAcceptCreditAdd);
    dlRaSocketListenStop = (int (*)(struct SocketListenInfoT[], unsigned int))HcclDlsymWithLog(handle_, "RaSocketListenStop");
    CHK_SMART_PTR_NULL(dlRaSocketListenStop);
    dlRaSocketRecv = (int (*)(const FdHandle, const void*, unsigned long long, unsigned long long*))HcclDlsym(
        handle_, "RaSocketRecv");
    CHK_SMART_PTR_NULL(dlRaSocketRecv);
    dlRaSocketSend = (int (*)(const FdHandle, const void*, unsigned long long, unsigned long long*))HcclDlsym(
        handle_, "RaSocketSend");
    CHK_SMART_PTR_NULL(dlRaSocketSend);
    dlRaSocketSendAsync
        = (int (*)(const FdHandle, const void*, unsigned long long, unsigned long long*, void**))HcclDlsym(
            handle_, "RaSocketSendAsync");
    if (dlRaSocketSendAsync == nullptr) {
        HCCL_WARNING("dlRaSocketSendAsync is nullptr, can not use RaSocketSendAsync");
    }
    dlRaSocketRecvAsync = (int (*)(const FdHandle, void*, unsigned long long, unsigned long long*, void**))HcclDlsym(
        handle_, "RaSocketRecvAsync");
    if (dlRaSocketRecvAsync == nullptr) {
        HCCL_WARNING("dlRaSocketRecvAsync is nullptr, can not use RaSocketRecvAsync");
    }
    dlRaGetAsyncReqResult = (int (*)(void*, struct AsyncReqResult*))HcclDlsymWithLog(handle_, "RaGetAsyncReqResult");
    if (dlRaGetAsyncReqResult == nullptr) {
        HCCL_WARNING("dlRaGetAsyncReqResult is nullptr, can not use RaGetAsyncReqResult");
    }
    dlRaSocketSetWhiteListStatus = (int (*)(unsigned int))HcclDlsymWithLog(handle_, "RaSocketSetWhiteListStatus");
    CHK_SMART_PTR_NULL(dlRaSocketSetWhiteListStatus);
    dlRaSocketGetWhiteListStatus = (int (*)(unsigned int*))HcclDlsymWithLog(handle_, "RaSocketGetWhiteListStatus");
    CHK_SMART_PTR_NULL(dlRaSocketGetWhiteListStatus);
    dlRaSocketWhiteListAdd
        = (int (*)(SocketHandle, struct SocketWlistInfoT[], unsigned int))HcclDlsymWithLog(handle_, "RaSocketWhiteListAdd");
    CHK_SMART_PTR_NULL(dlRaSocketWhiteListAdd);
    dlRaSocketWhiteListDel
        = (int (*)(SocketHandle, struct SocketWlistInfoT[], unsigned int))HcclDlsymWithLog(handle_, "RaSocketWhiteListDel");
    CHK_SMART_PTR_NULL(dlRaSocketWhiteListDel);
    /* 考虑兼容性问题，这里不校验dlRaGetIfNum是否为空，在使用处校验 */
    dlRaGetIfNum = (int (*)(struct RaGetIfattr* config, unsigned int* num))HcclDlsymWithLog(handle_, "RaGetIfnum");
    if (dlRaGetIfNum == nullptr) {
        HCCL_WARNING("dlRaGetIfNum is nullptr, can not use ra_get_ifnum");
    }

    dlRaGetIfAddress
        = (int (*)(struct RaGetIfattr* config, struct InterfaceInfo interface_infos[], unsigned int* num))HcclDlsym(
            handle_, "RaGetIfaddrs");
    CHK_SMART_PTR_NULL(dlRaGetIfAddress);
    dlRaGetInterfaceVersion
        = (int (*)(unsigned int phyId, unsigned int interface_opcode, unsigned int* interface_version))HcclDlsym(
            handle_, "RaGetInterfaceVersion");
    if (dlRaGetInterfaceVersion == nullptr) {
        HCCL_WARNING("dlRaGetInterfaceVersion is nullptr, can not use ra_get_interface_version");
    }
    dlRaEpollCtlAdd = (int (*)(const FdHandle fdHandle, RaEpollEvent event))HcclDlsymWithLog(handle_, "RaEpollCtlAdd");
    CHK_SMART_PTR_NULL(dlRaEpollCtlAdd);
    dlRaEpollCtlMod = (int (*)(const FdHandle fdHandle, RaEpollEvent event))HcclDlsymWithLog(handle_, "RaEpollCtlMod");
    CHK_SMART_PTR_NULL(dlRaEpollCtlMod);
    dlRaEpollCtlDel = (int (*)(const FdHandle fdHandle))HcclDlsymWithLog(handle_, "RaEpollCtlDel");
    CHK_SMART_PTR_NULL(dlRaEpollCtlDel);
    dlRaSetRecvDataCallback
        = (int (*)(const SocketHandle socketHandle, const void* callback))HcclDlsymWithLog(handle_, "RaSetTcpRecvCallback");
    CHK_SMART_PTR_NULL(dlRaSetRecvDataCallback);

    dlRaCreateEventHandle = (int (*)(int* event_handle))HcclDlsymWithLog(handle_, "RaCreateEventHandle");
    if (dlRaCreateEventHandle == nullptr) {
        HCCL_WARNING("dlRaCreateEventHandle is nullptr, can not use ra_create_event_handle");
    }
    dlRaCtlEventHandle = (int (*)(int event_handle, const void* fdHandle, int opcode, RaEpollEvent event))HcclDlsym(
        handle_, "RaCtlEventHandle");
    if (dlRaCtlEventHandle == nullptr) {
        HCCL_WARNING("dlRaCtlEventHandle is nullptr, can not use ra_ctl_event_handle");
    }
    dlRaWaitEventHandle = (int (*)(
        int event_handle, struct SocketEventInfoT* event_infos, int timeout, unsigned int maxevents,
        unsigned int* events_num))HcclDlsymWithLog(handle_, "RaWaitEventHandle");
    if (dlRaWaitEventHandle == nullptr) {
        HCCL_WARNING("dlRaWaitEventHandle is nullptr, can not use ra_wait_event_handle");
    }
    dlRaDestroyEventHandle = (int (*)(int* event_handle))HcclDlsymWithLog(handle_, "RaDestroyEventHandle");
    if (dlRaDestroyEventHandle == nullptr) {
        HCCL_WARNING("dlRaDestroyEventHandle is nullptr, can not use ra_destroy_event_handle");
    }

    dlRaGetSocketVnicIpInfos
        = (int (*)(unsigned int, enum IdType, unsigned int*, unsigned int, struct IpInfo infos[]))HcclDlsym(
            handle_, "RaSocketGetVnicIpInfos");
    CHK_SMART_PTR_NULL(dlRaGetSocketVnicIpInfos);

    dlRaRaGetTlsEnable = (int (*)(struct RaInfo*, bool*))HcclDlsymWithLog(handle_, "RaGetTlsEnable");
    if (dlRaRaGetTlsEnable == nullptr) {
        HCCL_WARNING("dlRaRaGetTlsEnable is nullptr, can not use ra_get_tls_enable");
    }

    dlRaSaveSnapShot = (int (*)(struct RaInfo*, enum SaveSnapshotAction))HcclDlsymWithLog(handle_, "RaSaveSnapshot");
    CHK_SMART_PTR_NULL(dlRaSaveSnapShot);

    dlRaRestoreSnapShot = (int (*)(struct RaInfo*))HcclDlsymWithLog(handle_, "RaRestoreSnapshot");
    CHK_SMART_PTR_NULL(dlRaRestoreSnapShot);

    dlRaGetHccnCfg = (int (*)(struct RaInfo*, enum HccnCfgKey, char*, int*))HcclDlsymWithLog(handle_, "RaGetHccnCfg");
    if (dlRaGetHccnCfg == nullptr) {
        HCCL_WARNING("dlRaGetHccnCfg is nullptr, can not use RaGetHccnCfg");
    }
    dlRaGetSecRandom = (int (*)(struct RaInfo* info, unsigned int*))HcclDlsymWithLog(handle_, "RaGetSecRandom");
    if (dlRaGetSecRandom == nullptr) {
        HCCL_WARNING("dlRaGetSecRandom is nullptr, can not use RaGetSecRandom");
    }
    dlRaGetDevEidInfoNum = (int (*)(RaInfo info, unsigned int*))HcclDlsymWithLog(handle_, "RaGetDevEidInfoNum");
    if (dlRaGetDevEidInfoNum == nullptr) {
        HCCL_WARNING("dlRaGetDevEidInfoNum is nullptr, can not use RaGetDevEidInfoNum");
    }
    dlRaGetDevEidInfoList = (int (*)(RaInfo info, struct HccpDevEidInfo* eid_info, unsigned int*))HcclDlsym(
        handle_, "RaGetDevEidInfoList");
    if (dlRaGetDevEidInfoList == nullptr) {
        HCCL_WARNING("dlRaGetDevEidInfoList is nullptr, can not use RaGetDevEidInfoList");
    }
    return HCCL_SUCCESS;
}

HcclResult DlRaFunction::DlRaFunctionInit()
{
    std::lock_guard<std::mutex> lock(handleMutex_);
    if (handle_ == nullptr) {
        handle_ = HcclDlopen("libra.so", RTLD_NOW);
        const char* errMsg = dlerror();
        CHK_PRT_RET(
            handle_ == nullptr,
            HCCL_ERROR(
                "dlopen [%s] failed, %s", "libra.so",
                (errMsg == nullptr) ? "please check the file exist or permission denied." : errMsg),
            HCCL_E_OPEN_FILE_FAILURE);
    }
    link_map* libraryMap = nullptr;
    if (dlinfo(handle_, RTLD_DI_LINKMAP, &libraryMap) == 0 && libraryMap != nullptr) {
        HCCL_INFO("[DlRaFunction] loaded libra.so from [%s]",
            (libraryMap->l_name == nullptr || libraryMap->l_name[0] == '\0') ? "<main program>" : libraryMap->l_name);
    } else {
        const char* error = dlerror();
        HCCL_WARNING("[DlRaFunction] failed to query the loaded libra.so path: %s",
            (error == nullptr) ? "dlinfo failed" : error);
    }
    dlRaInit = (int (*)(struct RaInitConfig*))HcclDlsymWithLog(handle_, "RaInit");
    CHK_SMART_PTR_NULL(dlRaInit);
    dlRaDeInit = (int (*)(struct RaInitConfig*))HcclDlsymWithLog(handle_, "RaDeinit");
    CHK_SMART_PTR_NULL(dlRaDeInit);
    CHK_RET(DlRaFunctionRdmaInit());
    CHK_RET(DlRaFunctionSocketInit());

    return HCCL_SUCCESS;
}
} // namespace hccl

#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <kern/task.h>
#include <IOKit/IOLocks.h>
#include <libkern/libkern.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include "PCIDevice.h"

namespace {

constexpr char kReportKey[] = "CUDASlotInfoReport";
constexpr char kProtocolKey[] = "CUDASlotInfoProtocol";
constexpr char kVersionKey[] = "Version";
constexpr char kRegistryIDKey[] = "RegistryID";

UInt32 ReadLittleEndian(const OSData *data, unsigned int length) {
    if (!data || data->getLength() < length || length > sizeof(UInt32)) {
        return 0;
    }

    const UInt8 *bytes = static_cast<const UInt8 *>(data->getBytesNoCopy());
    UInt32 value = 0;
    for (unsigned int index = 0; index < length; ++index) {
        value |= static_cast<UInt32>(bytes[index]) << (index * 8);
    }
    return value;
}

bool IsTargetGPU(IOService *device) {
    OSObject *vendorObject = device->copyProperty("vendor-id");
    OSObject *classObject = device->copyProperty("class-code");
    OSData *vendor = OSDynamicCast(OSData, vendorObject);
    OSData *classCode = OSDynamicCast(OSData, classObject);
    const bool matches =
        isNvidiaDisplayDevice(ReadLittleEndian(vendor, 2), ReadLittleEndian(classCode, 4));
    OSSafeReleaseNULL(vendorObject);
    OSSafeReleaseNULL(classObject);
    return matches;
}

} // namespace

class CUDASlotInfo : public IOService {
    OSDeclareDefaultStructors(CUDASlotInfo)

public:
    bool init(OSDictionary *dictionary = nullptr) APPLE_KEXT_OVERRIDE;
    bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    void free() APPLE_KEXT_OVERRIDE;
    IOReturn setProperties(OSObject *properties) APPLE_KEXT_OVERRIDE;

private:
    IOService *findTargetGPU(UInt64 registryID);
    IOReturn updateReport(UInt64 registryID, UInt32 version);

    IOLock *mLock;
    bool mRunning;
    UInt64 mPublishedRegistryID;
};

OSDefineMetaClassAndStructors(CUDASlotInfo, IOService)

bool CUDASlotInfo::init(OSDictionary *dictionary) {
    if (!IOService::init(dictionary)) {
        return false;
    }

    mLock = IOLockAlloc();
    mPublishedRegistryID = 0;
    return mLock != nullptr;
}

bool CUDASlotInfo::start(IOService *provider) {
    if (!IOService::start(provider)) {
        return false;
    }

    if (!setProperty(kProtocolKey, 2, 32)) {
        return false;
    }
    mRunning = true;
    registerService();
    return true;
}

void CUDASlotInfo::stop(IOService *provider) {
    if (mLock) {
        IOLockLock(mLock);
        mRunning = false;
        removeProperty(kReportKey);
        mPublishedRegistryID = 0;
        IOLockUnlock(mLock);
    }

    IOService::stop(provider);
}

void CUDASlotInfo::free() {
    if (mLock) {
        IOLockFree(mLock);
        mLock = nullptr;
    }

    IOService::free();
}

IOService *CUDASlotInfo::findTargetGPU(UInt64 registryID) {
    OSDictionary *matching = IOService::serviceMatching("IOPCIDevice");
    if (!matching) {
        return nullptr;
    }

    OSIterator *iterator = IOService::getMatchingServices(matching);
    matching->release();
    if (!iterator) {
        return nullptr;
    }

    IOService *result = nullptr;
    while (IOService *service = OSDynamicCast(IOService, iterator->getNextObject())) {
        if (service->getRegistryEntryID() != registryID || !IsTargetGPU(service)) {
            continue;
        }

        service->retain();
        result = service;
        break;
    }

    iterator->release();
    return result;
}

IOReturn CUDASlotInfo::setProperties(OSObject *properties) {
    if (IOUserClient::clientHasPrivilege(current_task(), kIOClientPrivilegeLocalUser)
        != kIOReturnSuccess) {
        return kIOReturnNotPrivileged;
    }
    OSDictionary *dictionary = OSDynamicCast(OSDictionary, properties);
    if (!dictionary || dictionary->getCount() != 2) {
        return kIOReturnBadArgument;
    }

    OSNumber *versionNumber = OSDynamicCast(OSNumber, dictionary->getObject(kVersionKey));
    OSNumber *registryNumber = OSDynamicCast(OSNumber, dictionary->getObject(kRegistryIDKey));
    if (!versionNumber || !registryNumber) {
        return kIOReturnBadArgument;
    }

    const UInt64 rawVersion = versionNumber->unsigned64BitValue();
    const UInt64 registryID = registryNumber->unsigned64BitValue();
    if (registryID == 0 || rawVersion > 99999 ||
        (rawVersion != 0 && (rawVersion < 1000 || rawVersion % 10 != 0))) {
        return kIOReturnBadArgument;
    }

    IOLockLock(mLock);
    IOReturn status = kIOReturnNotReady;
    if (mRunning && !isInactive()) {
        status = updateReport(registryID, static_cast<UInt32>(rawVersion));
    }
    IOLockUnlock(mLock);
    return status;
}

IOReturn CUDASlotInfo::updateReport(UInt64 registryID, UInt32 version) {
    if (!version) {
        if (mPublishedRegistryID && mPublishedRegistryID != registryID) {
            return kIOReturnBadArgument;
        }
        removeProperty(kReportKey);
        mPublishedRegistryID = 0;
        return kIOReturnSuccess;
    }

    IOService *device = findTargetGPU(registryID);
    if (!device) {
        return kIOReturnNotFound;
    }

    OSDictionary *report = OSDictionary::withCapacity(2);
    OSNumber *card = OSNumber::withNumber(registryID, 64);
    OSNumber *abi = OSNumber::withNumber(version, 32);
    IOReturn status = kIOReturnNoMemory;
    if (report && card && abi && report->setObject(kRegistryIDKey, card) &&
        report->setObject(kVersionKey, abi) && setProperty(kReportKey, report)) {
        mPublishedRegistryID = registryID;
        status = kIOReturnSuccess;
    }
    OSSafeReleaseNULL(abi);
    OSSafeReleaseNULL(card);
    OSSafeReleaseNULL(report);
    device->release();
    return status;
}

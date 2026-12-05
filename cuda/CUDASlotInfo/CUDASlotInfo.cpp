#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <kern/task.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOLib.h>
#include <libkern/libkern.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include "PCIDevice.h"

namespace {

constexpr char kSlotName[] = "AAPL,slot-name";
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

bool CopySlotText(OSObject *value, char *buffer, size_t capacity) {
    if (!value || !buffer || capacity < 2) {
        return false;
    }

    const char *source = nullptr;
    size_t sourceLength = 0;
    if (OSString *string = OSDynamicCast(OSString, value)) {
        source = string->getCStringNoCopy();
        sourceLength = string->getLength();
    } else if (OSData *data = OSDynamicCast(OSData, value)) {
        source = static_cast<const char *>(data->getBytesNoCopy());
        sourceLength = data->getLength();
    } else {
        return false;
    }

    if (!source || sourceLength == 0 || sourceLength >= capacity) {
        return false;
    }

    size_t outputLength = 0;
    for (size_t index = 0; index < sourceLength && source[index] != '\0'; ++index) {
        const unsigned char byte = static_cast<unsigned char>(source[index]);
        if (byte == '\n' || byte == '\r') {
            return false;
        }
        buffer[outputLength++] = static_cast<char>(byte);
    }

    if (outputLength == 0 || outputLength >= capacity) {
        return false;
    }
    buffer[outputLength] = '\0';
    return true;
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
    IOReturn updateSlot(UInt64 registryID, UInt32 version);
    struct SlotState {
        IOService *device;
        UInt64 registryID;
        OSObject *original;
        OSString *published;
        SlotState *next;
    };

    IOReturn restoreSlotName(const SlotState &slot);
    void removeSlot(SlotState **link);
    IOReturn publishSlot(SlotState &slot, UInt32 version);

    IOLock *mLock;
    bool mRunning;
    SlotState *mSlots;
};

OSDefineMetaClassAndStructors(CUDASlotInfo, IOService)

bool CUDASlotInfo::init(OSDictionary *dictionary) {
    if (!IOService::init(dictionary)) {
        return false;
    }

    mLock = IOLockAlloc();
    mRunning = false;
    mSlots = nullptr;
    return mLock != nullptr;
}

bool CUDASlotInfo::start(IOService *provider) {
    if (!IOService::start(provider)) {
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
        while (mSlots) {
            restoreSlotName(*mSlots);
            removeSlot(&mSlots);
        }
        IOLockUnlock(mLock);
    }

    IOService::stop(provider);
}

void CUDASlotInfo::free() {
    while (mSlots) {
        removeSlot(&mSlots);
    }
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

IOReturn CUDASlotInfo::restoreSlotName(const SlotState &slot) {
    if (slot.device->getProperty(kSlotName) != slot.published) {
        return kIOReturnExclusiveAccess;
    }
    return slot.device->setProperty(kSlotName, slot.original) ?
        kIOReturnSuccess : kIOReturnNoMemory;
}

void CUDASlotInfo::removeSlot(SlotState **link) {
    SlotState *slot = *link;
    *link = slot->next;
    OSSafeReleaseNULL(slot->published);
    OSSafeReleaseNULL(slot->original);
    slot->device->release();
    IOFree(slot, sizeof(*slot));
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
        status = updateSlot(registryID, static_cast<UInt32>(rawVersion));
    }
    IOLockUnlock(mLock);
    return status;
}

IOReturn CUDASlotInfo::updateSlot(UInt64 registryID, UInt32 version) {
    SlotState **link = &mSlots;
    while (*link && (*link)->registryID != registryID) {
        link = &(*link)->next;
    }

    if (version == 0) {
        if (!*link) {
            return kIOReturnSuccess;
        }
        IOReturn status = restoreSlotName(**link);
        if (status != kIOReturnNoMemory) {
            removeSlot(link);
        }
        return status;
    }

    if (!*link) {
        IOService *device = findTargetGPU(registryID);
        if (!device) {
            return kIOReturnNotFound;
        }
        SlotState *slot = static_cast<SlotState *>(IOMallocZero(sizeof(SlotState)));
        if (!slot) {
            device->release();
            return kIOReturnNoMemory;
        }
        slot->device = device;
        slot->registryID = registryID;
        slot->original = device->copyProperty(kSlotName);
        *link = slot;
    }

    IOReturn status = publishSlot(**link, version);
    if (!(*link)->published) {
        removeSlot(link);
    }
    return status;
}

IOReturn CUDASlotInfo::publishSlot(SlotState &slot, UInt32 version) {
    char originalText[128];
    if (!CopySlotText(slot.original, originalText, sizeof(originalText))) {
        return kIOReturnUnsupported;
    }
    char combinedText[256];
    int length = snprintf(combinedText, sizeof(combinedText),
                          "%s\n  CUDA 支持：\t%u.%u（兼容接口）",
                          originalText, version / 1000, (version % 1000) / 10);
    if (length <= 0 || static_cast<size_t>(length) >= sizeof(combinedText)) {
        return kIOReturnBadArgument;
    }

    OSObject *expected = slot.published ? slot.published : slot.original;
    if (slot.device->getProperty(kSlotName) != expected) {
        return kIOReturnExclusiveAccess;
    }
    if (slot.published && slot.published->isEqualTo(combinedText)) {
        return kIOReturnSuccess;
    }

    OSString *published = OSString::withCString(combinedText);
    if (!published) {
        return kIOReturnNoMemory;
    }
    if (!slot.device->setProperty(kSlotName, published)) {
        published->release();
        return kIOReturnNoMemory;
    }
    OSSafeReleaseNULL(slot.published);
    slot.published = published;
    return kIOReturnSuccess;
}

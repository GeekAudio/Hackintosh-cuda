#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include "PCIDevice.h"
#include "NvkDeviceInventory.h"

static id property(io_service_t node, NSString *key) {
    return CFBridgingRelease(IORegistryEntryCreateCFProperty(
        node, (__bridge CFStringRef)key, kCFAllocatorDefault, 0));
}

static uint32_t pciNumber(io_service_t node, NSString *key) {
    NSData *data = property(node, key);
    uint32_t value = 0;
    if ([data isKindOfClass:NSData.class] && data.length == sizeof(value))
        [data getBytes:&value length:sizeof(value)];
    return value;
}

@interface SlotCard : NSObject {
@public
    io_service_t entry;
    uint64_t registryID;
    uint32_t deviceID;
    NSString *pci;
}
@end

@implementation SlotCard
- (void)dealloc {
    if (entry) IOObjectRelease(entry);
}
@end

static NSArray<SlotCard *> *displayCards(void) {
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOPCIDevice"), &it))
        return nil;
    NSMutableArray<SlotCard *> *cards = [NSMutableArray array];
    io_service_t node;
    while ((node = IOIteratorNext(it))) {
        uint64_t registryID = 0;
        uint32_t deviceID = pciNumber(node, @"device-id");
        id pci = property(node, @"pcidebug");
        if (!isNvidiaDisplayDevice(pciNumber(node, @"vendor-id"), pciNumber(node, @"class-code")) ||
            !deviceID || deviceID > UINT16_MAX || ![pci isKindOfClass:NSString.class] ||
            IORegistryEntryGetRegistryEntryID(node, &registryID) || !registryID) {
            IOObjectRelease(node);
            continue;
        }
        SlotCard *card = [SlotCard new];
        card->entry = node;
        card->registryID = registryID;
        card->deviceID = deviceID;
        card->pci = pci;
        [cards addObject:card];
    }
    IOObjectRelease(it);
    return cards;
}

static NSString *slotText(io_service_t card) {
    id raw = property(card, @"AAPL,slot-name");
    if ([raw isKindOfClass:NSString.class]) return raw;
    if (![raw isKindOfClass:NSData.class] || ![raw length]) return nil;
    const char *bytes = [raw bytes];
    return [[NSString alloc] initWithBytes:bytes length:strnlen(bytes, [raw length])
                                  encoding:NSUTF8StringEncoding];
}

static NSString *pciLocation(unsigned domain, unsigned bus, unsigned device, unsigned function) {
    // pcidebug describes bus, device and function without the PCI domain.
    if (domain || bus > UINT8_MAX || device > 31 || function > 7) return nil;
    return [NSString stringWithFormat:@"%u:%u:%u", bus, device, function];
}

static void addLocation(NSMutableDictionary<NSString *, NSNumber *> *locations,
                        NSString *pci, uint32_t deviceID) {
    if (pci) locations[pci] = locations[pci] ? @(-1) : @(deviceID);
}

static void inventoryDevice(const NvkCudaPciDevice *device, void *opaque) {
    if (!device->device_id || device->device_id > UINT16_MAX) return;
    addLocation((__bridge NSMutableDictionary *)opaque,
                pciLocation(device->domain, device->bus, device->device, device->function),
                device->device_id);
}

static BOOL readLegacyLocations(void *lib, NSMutableDictionary<NSString *, NSNumber *> *locations) {
    int (*init)(unsigned) = dlsym(lib, "cuInit");
    int (*getCount)(int *) = dlsym(lib, "cuDeviceGetCount");
    int (*getDevice)(int *, int) = dlsym(lib, "cuDeviceGet");
    int (*getBusID)(char *, int, int) = dlsym(lib, "cuDeviceGetPCIBusId");
    int count = 0;
    if (!init || !getCount || !getDevice || !getBusID || init(0) ||
        getCount(&count) || count < 0) return NO;
    for (int i = 0; i < count; i++) {
        int device = -1;
        char address[32] = {0};
        if (getDevice(&device, i) || getBusID(address, sizeof(address), device)) continue;
        unsigned domain, bus, slot, function;
        int consumed = 0;
        if (sscanf(address, "%4x:%2x:%2x.%1x%n", &domain, &bus, &slot, &function, &consumed) == 4 &&
            address[consumed] == '\0') {
            addLocation(locations, pciLocation(domain, bus, slot, function), 0);
        }
    }
    return YES;
}

static int readVersion(NSString *library, NSString *companion, NSString *renderer,
                       NSMutableDictionary<NSString *, NSNumber *> *locations) {
    void *lib = dlopen(library.fileSystemRepresentation, RTLD_LOCAL | RTLD_NOW);
    if (!lib) return 0;
    int (*getVersion)(int *) = dlsym(lib, "cuDriverGetVersion");
    int version = 0;
    if (!getVersion || getVersion(&version) || version < 1000 || version >= 100000 || version % 10)
        return 0;
    NvkCudaEnumeratePciDevices enumerate = dlsym(lib, "nvkCudaEnumeratePciDevices_v1");
    if (enumerate)
        return enumerate(inventoryDevice, (__bridge void *)locations) == 0 ? version : 0;
    if (companion) {
        void *inventory = dlopen(companion.fileSystemRepresentation, RTLD_LOCAL | RTLD_NOW);
        if (!inventory) return 0;
        NvkCudaEnumeratePciDevicesFromICD fromICD =
            dlsym(inventory, "nvkCudaEnumeratePciDevicesFromICD_v1");
        BOOL success = fromICD &&
            fromICD(renderer.fileSystemRepresentation, inventoryDevice, (__bridge void *)locations) == 0;
        dlclose(inventory);
        return success ? version : 0;
    }
    return readLegacyLocations(lib, locations) ? version : 0;
}

static NSString *fileStamp(NSString *path) {
    struct stat st;
    if (!path.length || stat(path.fileSystemRepresentation, &st) != 0) return nil;
    return [NSString stringWithFormat:@"%@:%llu:%ld:%ld", path, (unsigned long long)st.st_ino,
            st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec];
}

static NSString *sdkRenderer(NSString *library) {
    const char *override = getenv("CUDA_VK_ICD_LIBRARY");
    if (override && *override) return @(override);
    NSString *root = library.stringByDeletingLastPathComponent.stringByDeletingLastPathComponent;
    NSString *bundled = [root stringByAppendingPathComponent:@"renderer/libvulkan_nouveau.dylib"];
    return [[NSFileManager defaultManager] fileExistsAtPath:bundled] ? bundled : nil;
}

static NSArray<SlotCard *> *matchedCards(NSArray<SlotCard *> *cards,
                                        NSDictionary<NSString *, NSNumber *> *locations) {
    NSCountedSet<NSString *> *seen = [NSCountedSet set];
    for (SlotCard *card in cards) [seen addObject:card->pci];
    NSMutableArray<SlotCard *> *matched = [NSMutableArray array];
    for (SlotCard *card in cards) {
        NSNumber *deviceID = locations[card->pci];
        if (deviceID && deviceID.intValue >= 0 && [seen countForObject:card->pci] == 1 &&
            (!deviceID.intValue || deviceID.unsignedIntValue == card->deviceID))
            [matched addObject:card];
    }
    return matched;
}

static BOOL reportHasMatchingSlot(NSArray *reports, uint32_t deviceID, NSString *slot) {
    NSString *expectedID = [NSString stringWithFormat:@"0x%04x", deviceID];
    for (NSDictionary *report in reports) {
        for (NSDictionary *gpu in report[@"_items"]) {
            id reportedID = gpu[@"spdisplays_device-id"];
            if ([reportedID isKindOfClass:NSString.class] &&
                [reportedID caseInsensitiveCompare:expectedID] == NSOrderedSame &&
                [gpu[@"sppci_slot_name"] isEqual:slot] &&
                gpu[@"spdisplays_mtlgpufamilysupport"]) return YES;
        }
    }
    return NO;
}

static NSString *checkReport(uint32_t deviceID, NSString *slot) {
    NSTask *task = [[NSTask alloc] init];
    NSPipe *output = [NSPipe pipe];
    task.executableURL = [NSURL fileURLWithPath:@"/usr/sbin/system_profiler"];
    task.arguments = @[@"-timeout", @"15", @"-xml", @"SPDisplaysDataType"];
    task.standardOutput = output;
    task.standardError = NSFileHandle.fileHandleWithNullDevice;
    if (![task launchAndReturnError:nil]) return @"report launch failed";
    NSData *data = [output.fileHandleForReading readDataToEndOfFile];
    [task waitUntilExit];
    if (task.terminationStatus) return @"report failed";
    NSArray *reports = [NSPropertyListSerialization propertyListWithData:data
                           options:NSPropertyListImmutable format:NULL error:nil];
    return reportHasMatchingSlot(reports, deviceID, slot) ? @"matched" : @"report mismatch";
}

static NSDictionary *syncCard(SlotCard *card, io_service_t service, int version, BOOL clear) {
    NSString *slot = slotText(card->entry);
    NSString *original = [slot componentsSeparatedByString:@"\n"].firstObject ?: @"";
    NSString *expected = version ? [NSString stringWithFormat:@"%@\n  CUDA 支持：\t%d.%d（兼容接口）",
                                     original, version / 1000, version % 1000 / 10] : original;
    NSDictionary *message = @{@"RegistryID": @(card->registryID), @"Version": @(version)};
    kern_return_t kr = slot.length ?
        IORegistryEntrySetCFProperties(service, (__bridge CFTypeRef)message) : kIOReturnUnsupported;
    NSString *actual = slotText(card->entry) ?: @"";
    NSString *result;
    if (kr) result = [NSString stringWithFormat:@"IOKit 0x%08x", kr];
    else if (![actual isEqual:expected]) result = @"registry mismatch";
    else if (version) result = checkReport(card->deviceID, expected);
    else result = clear ? @"cleared" : @"CUDA device or SDK unavailable";

    if (!kr && version && ![result isEqual:@"matched"]) {
        NSDictionary *reset = @{@"RegistryID": @(card->registryID), @"Version": @0};
        kern_return_t restored = IORegistryEntrySetCFProperties(service, (__bridge CFTypeRef)reset);
        actual = slotText(card->entry) ?: @"";
        result = [result stringByAppendingString:!restored && [actual isEqual:original]
                  ? @" (restored)" : @" (restore failed)"];
    }
    printf("Device=10de:%04x PCI=%s %s\n%s\n", card->deviceID, card->pci.UTF8String,
           result.UTF8String, actual.UTF8String);
    return @{@"PCI": card->pci, @"RegistryID": @(card->registryID), @"Version": @(version),
             @"Slot": actual, @"Report": result};
}

static BOOL cacheMatches(NSDictionary *previous, NSString *stamp, NSDictionary *topology) {
    NSArray *saved = previous[@"Cards"];
    if (![stamp isEqual:previous[@"SDK"]] || ![topology isEqual:previous[@"Topology"]] ||
        ![previous[@"Report"] isEqual:@"matched"] || ![saved isKindOfClass:NSArray.class] ||
        !saved.count) return NO;
    for (NSDictionary *card in saved) {
        if (![card[@"Report"] isEqual:@"matched"] ||
            ![card[@"Slot"] isEqual:topology[[card[@"RegistryID"] stringValue]][@"Slot"]]) return NO;
    }
    return YES;
}

static int updateCards(NSString *mode, io_service_t service) {
    BOOL probe = [mode isEqual:@"--probe"];
    BOOL clear = [mode isEqual:@"--clear"];
    NSArray<SlotCard *> *cards = displayCards();
    if (!cards) return 3;
    NSString *base = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support/GeekAudio"];
    NSString *stateFile = [base stringByAppendingPathComponent:@"CUDASlotInfo/status.plist"];
    NSString *lib = [[base stringByAppendingPathComponent:@"NVK-CUDA-SDK/current/bin/libcuda.dylib"]
                        stringByResolvingSymlinksInPath];
    NSString *directory = NSBundle.mainBundle.executablePath.stringByDeletingLastPathComponent;
    NSString *companion = [directory stringByAppendingPathComponent:@"libcuda-slot-inventory.dylib"];
    NSString *renderer = sdkRenderer(lib);
    NSString *libraryStamp = fileStamp(lib);
    NSString *inventoryStamp = fileStamp(companion);
    NSString *stamp = [NSString stringWithFormat:@"%@|%@|%@", libraryStamp ?: @"missing",
                       inventoryStamp ?: @"missing", fileStamp(renderer) ?: @"system"];
    NSDictionary *previous = [NSDictionary dictionaryWithContentsOfFile:stateFile];
    NSMutableDictionary *topology = [NSMutableDictionary dictionary];
    for (SlotCard *card in cards) {
        topology[@(card->registryID).stringValue] = @{
            @"PCI": card->pci, @"DeviceID": @(card->deviceID), @"Slot": slotText(card->entry) ?: @""
        };
    }
    if ([mode isEqual:@"--auto"] && cacheMatches(previous, stamp, topology)) return 0;

    NSMutableDictionary<NSString *, NSNumber *> *locations = [NSMutableDictionary dictionary];
    int version = libraryStamp && !clear ?
        readVersion(lib, inventoryStamp ? companion : nil, renderer, locations) : 0;
    if (libraryStamp && !clear && !version) {
        fprintf(stderr, "CUDA device inventory unavailable\n");
        return 5;
    }
    NSArray<SlotCard *> *matched = matchedCards(cards, locations);
    if (probe) {
        for (SlotCard *card in matched) {
            printf("PCI=%s RegistryID=%llu Version=%d Service=%s Device=10de:%04x\n",
                   card->pci.UTF8String, card->registryID, version, service ? "loaded" : "absent", card->deviceID);
        }
        return matched.count ? 0 : 5;
    }

    NSMutableArray<NSDictionary *> *results = [NSMutableArray array];
    BOOL success = clear || matched.count > 0;
    for (SlotCard *card in cards) {
        BOOL publish = [matched containsObject:card];
        NSString *slot = slotText(card->entry);
        // Each clear targets the identified registry entry. The kext restores
        // only the slot value it still owns for that device.
        if (!publish && ![slot containsString:@"\n  CUDA 支持：\t"]) continue;
        NSDictionary *result = syncCard(card, service, publish ? version : 0, !publish);
        success &= [result[@"Report"] isEqual:publish ? @"matched" : @"cleared"];
        [results addObject:result];
        topology[@(card->registryID).stringValue] = @{
            @"PCI": card->pci, @"DeviceID": @(card->deviceID), @"Slot": result[@"Slot"]
        };
    }
    NSMutableDictionary *state = [@{@"Time": NSDate.date, @"SDK": stamp, @"Version": @(version),
        @"Report": success ? (clear ? @"cleared" : @"matched") : @"not matched",
        @"Cards": results, @"Topology": topology} mutableCopy];
    if (results.count == 1) {
        for (NSString *key in @[@"PCI", @"RegistryID", @"Slot"])
            state[key] = results.firstObject[key];
    }
    if (![state writeToFile:stateFile atomically:YES]) return 6;
    return success ? 0 : 7;
}

static int run(NSString *mode) {
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("CUDASlotInfo"));
    if (!service && ![mode isEqual:@"--probe"]) {
        fprintf(stderr, "CUDASlotInfo service unavailable\n");
        return 2;
    }
    int result = updateCards(mode, service);
    if (service) IOObjectRelease(service);
    return result;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *mode = argc == 2 ? @(argv[1]) : @"--sync";
        if (argc > 2 || ![@[@"--probe", @"--sync", @"--clear", @"--auto"] containsObject:mode])
            return 64;
        // The SDK lives in the user's home directory.
        if (geteuid() == 0 || getuid() != geteuid()) return 77;
        return run(mode);
    }
}

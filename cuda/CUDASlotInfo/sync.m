#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include "PCIDevice.h"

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

// With CUDA addresses, select the unique registry device backed by the driver.
static io_service_t findCard(NSSet<NSString *> *locations, uint64_t registryID) {
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOPCIDevice"), &it))
        return IO_OBJECT_NULL;
    io_service_t found = IO_OBJECT_NULL, node;
    while ((node = IOIteratorNext(it))) {
        uint64_t nodeID = 0;
        if (!isNvidiaDisplayDevice(pciNumber(node, @"vendor-id"), pciNumber(node, @"class-code")) ||
            (registryID && (IORegistryEntryGetRegistryEntryID(node, &nodeID) || nodeID != registryID))) {
            IOObjectRelease(node);
            continue;
        }
        if (locations) {
            id pci = property(node, @"pcidebug");
            if (![pci isKindOfClass:NSString.class] || ![locations containsObject:pci]) {
                IOObjectRelease(node);
                continue;
            }
        }
        if (found) {
            IOObjectRelease(node);
            IOObjectRelease(found);
            found = IO_OBJECT_NULL;
            break;
        }
        found = node;
    }
    IOObjectRelease(it);
    return found;
}

static NSString *slotText(io_service_t card) {
    id raw = property(card, @"AAPL,slot-name");
    if ([raw isKindOfClass:NSString.class]) return raw;
    if (![raw isKindOfClass:NSData.class] || ![raw length]) return nil;
    const char *bytes = [raw bytes];
    return [[NSString alloc] initWithBytes:bytes length:strnlen(bytes, [raw length])
                                  encoding:NSUTF8StringEncoding];
}

static NSString *pciLocation(const char *address) {
    unsigned segment, bus, slot, function;
    int consumed = 0;
    // pcidebug has bus, device and function fields but no PCI segment.
    if (sscanf(address, "%4x:%2x:%2x.%1x%n", &segment, &bus, &slot, &function, &consumed) != 4 ||
        address[consumed] != '\0' || segment || slot > 31 || function > 7) return nil;
    return [NSString stringWithFormat:@"%u:%u:%u", bus, slot, function];
}

static int readVersion(NSString *library, NSMutableSet<NSString *> *locations) {
    void *lib = dlopen(library.fileSystemRepresentation, RTLD_LOCAL | RTLD_NOW);
    if (!lib) return 0;
    int (*init)(unsigned) = dlsym(lib, "cuInit");
    int (*getVersion)(int *) = dlsym(lib, "cuDriverGetVersion");
    int (*getCount)(int *) = dlsym(lib, "cuDeviceGetCount");
    int (*getDevice)(int *, int) = dlsym(lib, "cuDeviceGet");
    int (*getBusID)(char *, int, int) = dlsym(lib, "cuDeviceGetPCIBusId");
    int count = 0, version = 0;
    if (!init || !getVersion || !getCount || !getDevice || !getBusID || init(0) ||
        getCount(&count) || getVersion(&version) ||
        version < 1000 || version >= 100000 || version % 10) return 0;
    for (int i = 0; i < count; i++) {
        int device = -1;
        char address[32] = {0};
        if (getDevice(&device, i) || getBusID(address, sizeof(address), device)) continue;
        NSString *location = pciLocation(address);
        if (location) [locations addObject:location];
    }
    return version;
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

static int syncCard(io_service_t card, io_service_t service, NSString *mode,
                    int version, NSString *stamp, NSString *stateFile) {
    uint64_t entryID = 0;
    if (IORegistryEntryGetRegistryEntryID(card, &entryID)) return 3;
    NSString *pci = property(card, @"pcidebug");
    NSString *slot = slotText(card);
    uint32_t deviceID = pciNumber(card, @"device-id");
    if (!slot.length || ![pci isKindOfClass:NSString.class] || !deviceID || deviceID > UINT16_MAX) return 4;
    NSString *original = [slot componentsSeparatedByString:@"\n"].firstObject;
    NSString *expected = version ? [NSString stringWithFormat:@"%@\n  CUDA 支持：\t%d.%d（兼容接口）",
                                     original, version / 1000, version % 1000 / 10] : original;
    if ([mode isEqual:@"--probe"]) {
        printf("PCI=%s RegistryID=%llu Version=%d Service=%s Device=10de:%04x\n%s\n", pci.UTF8String,
            entryID, version, service ? "loaded" : "absent", deviceID, expected.UTF8String);
        return version ? 0 : 5;
    }
    NSDictionary *message = @{@"RegistryID": @(entryID), @"Version": @(version)};
    kern_return_t kr = IORegistryEntrySetCFProperties(service, (__bridge CFTypeRef)message);
    NSString *actual = slotText(card) ?: @"";
    NSString *result;
    if (kr) result = [NSString stringWithFormat:@"IOKit 0x%08x", kr];
    else if (![actual isEqual:expected]) result = @"registry mismatch";
    else if (version) result = checkReport(deviceID, expected);
    else result = [mode isEqual:@"--clear"] ? @"cleared" : @"CUDA device or SDK unavailable";
    if (!kr && version && ![result isEqual:@"matched"]) {
        NSDictionary *reset = @{@"RegistryID": @(entryID), @"Version": @0};
        kern_return_t restored = IORegistryEntrySetCFProperties(service, (__bridge CFTypeRef)reset);
        actual = slotText(card) ?: @"";
        result = [result stringByAppendingString:!restored && [actual isEqual:original]
                  ? @" (restored)" : @" (restore failed)"];
    }
    NSDictionary *state = @{@"Time": NSDate.date, @"PCI": pci, @"SDK": stamp, @"RegistryID": @(entryID),
                            @"Version": @(version), @"Slot": actual, @"Report": result};
    if (![state writeToFile:stateFile atomically:YES]) return 6;
    printf("%s\n%s\n", result.UTF8String, actual.UTF8String);
    return [result isEqual:@"matched"] || [result isEqual:@"cleared"] ? 0 : 7;
}

static int run(NSString *mode) {
    BOOL probe = [mode isEqual:@"--probe"];
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("CUDASlotInfo"));
    if (!service && !probe) {
        fprintf(stderr, "CUDASlotInfo service unavailable\n");
        return 2;
    }
    NSString *base = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support/GeekAudio"];
    NSString *stateFile = [base stringByAppendingPathComponent:@"CUDASlotInfo/status.plist"];
    NSString *lib = [[base stringByAppendingPathComponent:@"NVK-CUDA-SDK/current/bin/libcuda.dylib"]
                        stringByResolvingSymlinksInPath];
    struct stat st;
    BOOL available = stat(lib.fileSystemRepresentation, &st) == 0;
    NSString *stamp = available ? [NSString stringWithFormat:@"%@:%llu:%ld:%ld", lib,
        (unsigned long long)st.st_ino, st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec] : @"missing";
    NSDictionary *previous = [NSDictionary dictionaryWithContentsOfFile:stateFile];
    uint64_t previousID = [previous[@"RegistryID"] unsignedLongLongValue];
    if ([mode isEqual:@"--auto"] && previousID && [stamp isEqual:previous[@"SDK"]] &&
        [previous[@"Report"] isEqual:@"matched"] && [previous[@"Version"] intValue] > 0) {
        io_service_t previousCard = findCard(nil, previousID);
        if (previousCard) {
            BOOL unchanged = [slotText(previousCard) isEqual:previous[@"Slot"]];
            IOObjectRelease(previousCard);
            if (unchanged) {
                IOObjectRelease(service);
                return 0;
            }
        }
    }

    int version = 0;
    io_service_t card = IO_OBJECT_NULL;
    if (available && ![mode isEqual:@"--clear"]) {
        NSMutableSet<NSString *> *locations = [NSMutableSet set];
        int reportedVersion = readVersion(lib, locations);
        if (reportedVersion && locations.count) card = findCard(locations, 0);
        if (card) version = reportedVersion;
    }
    // Clearing a previous slot also works when the CUDA library is unavailable.
    if (!card && !probe && previousID) card = findCard(nil, previousID);
    if (!card) card = findCard(nil, 0);
    int result = card ? syncCard(card, service, mode, version, stamp, stateFile) : 3;
    if (card) IOObjectRelease(card);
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

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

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

// A single RTX 3080 on PCI segment 0 is supported by this test build.
static io_service_t findCard(void) {
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOPCIDevice"), &it))
        return IO_OBJECT_NULL;
    io_service_t found = IO_OBJECT_NULL, node;
    while ((node = IOIteratorNext(it))) {
        if (pciNumber(node, @"vendor-id") != 0x10de || pciNumber(node, @"device-id") != 0x2206 ||
            (pciNumber(node, @"class-code") >> 16) != 3) {
            IOObjectRelease(node);
            continue;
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

static int readVersion(NSString *library, NSString *pci) {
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
        unsigned segment, bus, slot, function;
        if (sscanf(address, "%x:%x:%x.%x", &segment, &bus, &slot, &function) != 4 || segment)
            continue;
        NSString *location = [NSString stringWithFormat:@"%u:%u:%u", bus, slot, function];
        if ([location isEqual:pci]) return version;
    }
    return 0;
}

static NSString *checkReport(NSString *slot) {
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
    for (NSDictionary *report in reports) {
        for (NSDictionary *gpu in report[@"_items"]) {
            if ([gpu[@"spdisplays_device-id"] isEqual:@"0x2206"] &&
                [gpu[@"sppci_slot_name"] isEqual:slot] &&
                gpu[@"spdisplays_mtlgpufamilysupport"]) return @"matched";
        }
    }
    return @"report mismatch";
}

static int run(NSString *mode) {
    BOOL probe = [mode isEqual:@"--probe"];
    BOOL clear = [mode isEqual:@"--clear"];
    NSString *base = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support/GeekAudio"];
    NSString *stateFile = [base stringByAppendingPathComponent:@"CUDASlotInfo/status.plist"];
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("CUDASlotInfo"));
    if (!service && !probe) {
        fprintf(stderr, "CUDASlotInfo service unavailable\n");
        return 2;
    }
    io_service_t card = findCard();
    uint64_t entryID = 0;
    if (!card || IORegistryEntryGetRegistryEntryID(card, &entryID)) return 3;
    NSString *pci = property(card, @"pcidebug");
    NSString *slot = slotText(card);
    if (!slot.length || ![pci isKindOfClass:NSString.class]) return 4;

    NSString *lib = [[base stringByAppendingPathComponent:@"NVK-CUDA-SDK/current/bin/libcuda.dylib"]
                        stringByResolvingSymlinksInPath];
    struct stat st;
    BOOL available = stat(lib.fileSystemRepresentation, &st) == 0;
    NSString *stamp = available ? [NSString stringWithFormat:@"%@:%llu:%ld:%ld", lib,
        (unsigned long long)st.st_ino, st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec] : @"missing";
    NSDictionary *previous = [NSDictionary dictionaryWithContentsOfFile:stateFile];
    if ([mode isEqual:@"--auto"] && [stamp isEqual:previous[@"SDK"]] &&
        [slot isEqual:previous[@"Slot"]] && [@(entryID) isEqual:previous[@"RegistryID"]] &&
        [previous[@"Report"] isEqual:@"matched"] && [previous[@"Version"] intValue] > 0) return 0;

    int version = available && !clear ? readVersion(lib, pci) : 0;
    NSString *original = [slot componentsSeparatedByString:@"\n"].firstObject;
    NSString *expected = version ? [NSString stringWithFormat:@"%@\n  CUDA 支持：\t%d.%d（兼容接口）",
                                     original, version / 1000, version % 1000 / 10] : original;
    if (probe) {
        printf("PCI=%s RegistryID=%llu Version=%d Service=%s\n%s\n", pci.UTF8String,
            entryID, version, service ? "loaded" : "absent", expected.UTF8String);
        return version ? 0 : 5;
    }
    NSDictionary *message = @{@"RegistryID": @(entryID), @"Version": @(version)};
    kern_return_t kr = IORegistryEntrySetCFProperties(service, (__bridge CFTypeRef)message);
    NSString *actual = slotText(card) ?: @"";
    NSString *result;
    if (kr) result = [NSString stringWithFormat:@"IOKit 0x%08x", kr];
    else if (![actual isEqual:expected]) result = @"registry mismatch";
    else if (version) result = checkReport(expected);
    else result = clear ? @"cleared" : @"CUDA device or SDK unavailable";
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

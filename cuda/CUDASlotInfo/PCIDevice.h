#ifndef CUDA_SLOT_INFO_PCI_DEVICE_H
#define CUDA_SLOT_INFO_PCI_DEVICE_H

#include <stdint.h>

static inline int isNvidiaDisplayDevice(uint32_t vendorID, uint32_t classCode) {
    return vendorID == 0x10de && ((classCode >> 16) & 0xff) == 0x03;
}

#endif

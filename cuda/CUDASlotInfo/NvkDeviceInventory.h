#ifndef NVK_CUDA_DEVICE_INVENTORY_H
#define NVK_CUDA_DEVICE_INVENTORY_H

#include <stdint.h>

typedef struct NvkCudaPciDevice {
    uint32_t domain;
    uint32_t bus;
    uint32_t device;
    uint32_t function;
    uint32_t device_id;
} NvkCudaPciDevice;

typedef void (*NvkCudaPciDeviceVisitor)(const NvkCudaPciDevice *device, void *opaque);
typedef int (*NvkCudaEnumeratePciDevices)(NvkCudaPciDeviceVisitor visit, void *opaque);
typedef int (*NvkCudaEnumeratePciDevicesFromICD)(const char *icd_path,
                                              NvkCudaPciDeviceVisitor visit, void *opaque);

/* Discover NVK CUDA-capable adapters for diagnostics. The callback's record
 * is valid during that call. Discard the scan on a nonzero return. */
int nvkCudaEnumeratePciDevices_v1(NvkCudaPciDeviceVisitor visit, void *opaque);
int nvkCudaEnumeratePciDevicesFromICD_v1(const char *icd_path,
                                       NvkCudaPciDeviceVisitor visit, void *opaque);

#endif

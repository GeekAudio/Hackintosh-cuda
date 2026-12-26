#ifndef NVK_CUDA_DRIVER_STATE_LOCK_H
#define NVK_CUDA_DRIVER_STATE_LOCK_H

#include <stdbool.h>

/* The Driver API can call another Driver entry point on the same thread.
 * The outermost acquisition serializes changes to host-side Driver state. */
bool nvk_cuda_driver_state_lock(void);
extern _Thread_local bool nvk_cuda_in_stream_callback;
void nvk_cuda_driver_state_unlock(void);

/* Release the underlying mutex while keeping the caller's nesting depth.
 * The caller must pin any objects it will access without the mutex. */
unsigned int nvk_cuda_driver_state_suspend(void);
void nvk_cuda_driver_state_resume(unsigned int depth);


static inline void nvk_cuda_driver_guard_release(bool *locked)
{
    if (*locked)
        nvk_cuda_driver_state_unlock();
}

/* Use at API boundaries that read or change Driver-owned mutable state. */
#define NVK_CUDA_DRIVER_GUARD() \
    if (nvk_cuda_in_stream_callback) \
        return CUDA_ERROR_NOT_PERMITTED; \
    bool guard_locked __attribute__((cleanup(nvk_cuda_driver_guard_release))) = \
        nvk_cuda_driver_state_lock(); \
    if (!guard_locked) \
        return CUDA_ERROR_UNKNOWN

#endif

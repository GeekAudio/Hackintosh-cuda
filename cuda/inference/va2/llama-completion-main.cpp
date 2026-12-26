/* Replacement for llama.cpp b12921 tools/completion/main.cpp. This is the
 * tiny original entry, with an early package-specific VA reservation. */
#include "va-entry.h"
int llama_completion(int argc, char ** argv);
int main(int argc, char ** argv) {
    if (int result = nvk_inference_va_entry(argv))
        return result;
    return llama_completion(argc, argv);
}

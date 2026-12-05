# Match b12921's backend source selection, including its generated template list.
set(cuda_src "${GGML_SOURCE_DIR}/src/ggml-cuda")
file(SHA256 "${cuda_src}/CMakeLists.txt" source_rules_sha)
file(SHA256 "${GGML_SOURCE_DIR}/cmake/common.cmake" common_rules_sha)
if(NOT source_rules_sha STREQUAL "2ded7ecb6f9aecc42621724c8a134a6ce0a1804a0bec2b9d738a319b64f734bb" OR
   NOT common_rules_sha STREQUAL "f4d28f9aa50c19c1f2d3839cffe8a75eba6fdd9e1622da9d939dcde909888361")
    message(FATAL_ERROR "The CUDA source-selection rules differ from llama.cpp b12921")
endif()

set(NVK_CUDA_SDK_BIN "$ENV{NVK_CUDA_SDK_BIN}" CACHE PATH "Native macOS CUDA SDK binaries")
set(COMPILE_CU_OBJECT "$ENV{COMPILE_CU_OBJECT}" CACHE FILEPATH "CUDA to Mach-O compiler wrapper")
if(NOT COMPILE_CU_OBJECT)
    set(COMPILE_CU_OBJECT "${NVK_CUDA_SDK_BIN}/compile-cu-object")
endif()
get_filename_component(compiler_dir "${COMPILE_CU_OBJECT}" DIRECTORY)
set(entry_checker "$ENV{ENTRY_CHECKER}")
if(NOT entry_checker)
    set(entry_checker "${compiler_dir}/verify_host_entries.py")
endif()
set(CUBLAS_INCLUDE "$ENV{CUBLAS_INCLUDE}" CACHE PATH "Official cuBLAS headers")
set(NVML_INCLUDE "$ENV{NVML_INCLUDE}" CACHE PATH "Official NVML headers")
set(NVK_CUDA_GPU_ARCH "sm_86" CACHE STRING "Native CUDA device target")
set_property(CACHE NVK_CUDA_GPU_ARCH PROPERTY STRINGS sm_86 sm_89 sm_120)
if(NOT NVK_CUDA_GPU_ARCH MATCHES "^sm_(86|89|120)$")
    message(FATAL_ERROR "NVK_CUDA_GPU_ARCH must be sm_86, sm_89 or sm_120")
endif()
option(NVK_CUDA_SM120_NO_DEVICE_VPRINTF
    "Use an NVK-safe trap instead of the upstream sm_120 device diagnostic call" OFF)
option(NVK_CUDA_SM120_SOFTMAX_SHARED_LIMIT
    "Use the kernel's remaining shared memory for sm_120 Softmax dispatch" OFF)
if(NVK_CUDA_SM120_NO_DEVICE_VPRINTF AND NOT NVK_CUDA_GPU_ARCH STREQUAL "sm_120")
    message(FATAL_ERROR "NVK_CUDA_SM120_NO_DEVICE_VPRINTF requires NVK_CUDA_GPU_ARCH=sm_120")
endif()
if(NVK_CUDA_SM120_SOFTMAX_SHARED_LIMIT AND NOT NVK_CUDA_GPU_ARCH STREQUAL "sm_120")
    message(FATAL_ERROR "NVK_CUDA_SM120_SOFTMAX_SHARED_LIMIT requires NVK_CUDA_GPU_ARCH=sm_120")
endif()
set(cuda_object_root "${CMAKE_CURRENT_BINARY_DIR}/cuda-objects")
if(NOT NVK_CUDA_GPU_ARCH STREQUAL "sm_86")
    string(APPEND cuda_object_root "/${NVK_CUDA_GPU_ARCH}")
endif()
set(quantize_split_recipe "${CMAKE_CURRENT_LIST_DIR}/build-quantize-split.sh")
set(quantize_split_assembler "${CMAKE_CURRENT_LIST_DIR}/assemble-quantize-split.py")
set(quantize_ptxjit "$ENV{PTXJIT}")
if(NOT quantize_ptxjit)
    set(quantize_ptxjit "${compiler_dir}/ptxjit")
endif()
set(quantize_make_nvfatbin "$ENV{MAKE_NVFATBIN}")
if(NOT quantize_make_nvfatbin)
    set(quantize_make_nvfatbin "${compiler_dir}/make_nvfatbin")
endif()
foreach(input IN ITEMS "${quantize_ptxjit}" "${quantize_make_nvfatbin}")
    if(NOT EXISTS "${input}")
        message(FATAL_ERROR "Missing quantize split tool ${input}")
    endif()
endforeach()
foreach(input IN ITEMS "${COMPILE_CU_OBJECT}" "${entry_checker}" "${CUBLAS_INCLUDE}/cublas_v2.h" "${NVML_INCLUDE}/nvml.h")
    if(NOT EXISTS "${input}")
        message(FATAL_ERROR "Missing CUDA backend build input ${input}")
    endif()
endforeach()

set(GGML_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3")
include("${GGML_SOURCE_DIR}/cmake/common.cmake")
ggml_cuda_fattn_instances("${cuda_src}" attention_sources)
file(GLOB units CONFIGURE_DEPENDS "${cuda_src}/*.cu"
    "${cuda_src}/template-instances/mmq*.cu" "${cuda_src}/template-instances/mmf*.cu")
list(APPEND units ${attention_sources})
list(REMOVE_DUPLICATES units)
list(SORT units)
list(LENGTH units unit_count)
if(NOT unit_count EQUAL 152)
    message(FATAL_ERROR "Expected the 152 b12921 CUDA translation units, found ${unit_count}")
endif()

get_directory_property(defs COMPILE_DEFINITIONS)
list(TRANSFORM defs PREPEND "-D")
# Keep build-machine paths out of the binary (assert and __FILE__ strings).
set(compile_flags -O2 -DNDEBUG -DGGML_BACKEND_DL -DGGML_CUDA_NO_VMM
    "-ffile-prefix-map=${GGML_SOURCE_DIR}=ggml" "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
    -DGGML_CUDA_NO_PEER_COPY ${defs} -I "${GGML_SOURCE_DIR}/include" -I "${GGML_SOURCE_DIR}/src"
    -I "${cuda_src}" -I "${NVML_INCLUDE}" -I "${CUBLAS_INCLUDE}")
# The flash-attention instances above are always compiled; this only decides
# whether ggml may select them. They are what speculative block drafters such
# as DFlash require (-fa on).
option(GGML_CUDA_FA "Let ggml select the compiled flash-attention kernels" OFF)
if(NOT GGML_CUDA_FA)
    list(APPEND compile_flags -DGGML_CUDA_NO_FA)
endif()
option(NVK_CUDA_FA_COMPAT_TILE
    "Use the bounded generic TILE fallback for compatible F16 128-wide FA companion builds" OFF)
if(NVK_CUDA_FA_COMPAT_TILE)
    if(NOT GGML_CUDA_FA)
        message(FATAL_ERROR "NVK_CUDA_FA_COMPAT_TILE requires GGML_CUDA_FA=ON")
    endif()
    if(NOT NVK_CUDA_GPU_ARCH MATCHES "^sm_(86|89|120)$")
        message(FATAL_ERROR "NVK_CUDA_FA_COMPAT_TILE requires a supported NVK CUDA architecture")
    endif()
endif()
option(GGML_CUDA_GRAPHS "Enable the upstream CUDA Graph execution path" OFF)
if(GGML_CUDA_GRAPHS)
    list(APPEND compile_flags -DGGML_CUDA_USE_GRAPHS)
endif()
# b12921 Flash Attention emits PTX instructions newer than PTX 7.0 on Ampere.
# Keep ordinary sm_86 builds on PTX 7.0; request the newer ISA only for an FA
# plugin, where nvJitLink 12.9 understands the emitted instructions.
set(nvk_cuda_ptx_feature "")
if(GGML_CUDA_FA AND NVK_CUDA_GPU_ARCH STREQUAL "sm_86")
    set(nvk_cuda_ptx_feature "+ptx87")
endif()
set(arch_inputs)
if(NVK_CUDA_GPU_ARCH STREQUAL "sm_89" OR NVK_CUDA_GPU_ARCH STREQUAL "sm_120")
    file(REAL_PATH "${cuda_src}/common.cuh" common_header)
    file(SHA256 "${common_header}" common_header_sha)
    if(NOT common_header_sha STREQUAL "f6dba891a7126a071ed1d8c94a58c248ab4c5f621692e0cf8c97ccf5640444d9")
        message(FATAL_ERROR "The CUDA compatibility overlay requires the pinned b12921 common.cuh")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${common_header}")
    file(READ "${common_header}" common_header_text)
    if(NVK_CUDA_GPU_ARCH STREQUAL "sm_89" OR NVK_CUDA_SM120_NO_DEVICE_VPRINTF)
        # Keep the unsupported-device trap without importing CUDA device vprintf.
        set(no_device_code_macro
            "#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))")
        string(FIND "${common_header_text}" "${no_device_code_macro}" no_device_code_macro_offset)
        if(no_device_code_macro_offset EQUAL -1)
            message(FATAL_ERROR "The CUDA compatibility overlay could not find NO_DEVICE_CODE")
        endif()
        string(REPLACE "${no_device_code_macro}" "#define NO_DEVICE_CODE __trap()"
            common_header_text "${common_header_text}")
    endif()
    if(NVK_CUDA_GPU_ARCH STREQUAL "sm_120")
        # Plain sm_120 uses upstream's generic FP4 path in host and device code.
        string(REPLACE "#    define BLACKWELL_MMA_AVAILABLE"
            "/* The plain sm_120 build uses the generic FP4 kernels. */"
            common_header_text "${common_header_text}")
        string(REPLACE [=[    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_BLACKWELL &&
           ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_RUBIN;]=]
            "    GGML_UNUSED(cc);\n    return false;"
            common_header_text "${common_header_text}")
    endif()
    set(compatible_header "${CMAKE_CURRENT_BINARY_DIR}/${NVK_CUDA_GPU_ARCH}-common.cuh")
    file(CONFIGURE OUTPUT "${compatible_header}" CONTENT "@common_header_text@" @ONLY)
    set(arch_overlay "${CMAKE_CURRENT_BINARY_DIR}/${NVK_CUDA_GPU_ARCH}-overlay.json")
    foreach(path_var IN ITEMS common_header compatible_header)
        string(REPLACE "\\" "\\\\" escaped "${${path_var}}")
        string(REPLACE "\"" "\\\"" ${path_var}_json "${escaped}")
    endforeach()
    file(CONFIGURE OUTPUT "${arch_overlay}" CONTENT [=[
{"version":0,"use-external-names":false,"roots":[{"type":"file","name":"@common_header_json@","external-contents":"@compatible_header_json@"}]}
]=] @ONLY)
    list(APPEND compile_flags -ivfsoverlay "${arch_overlay}")
    list(APPEND arch_inputs "${arch_overlay}" "${compatible_header}")
endif()
file(GLOB public_headers CONFIGURE_DEPENDS "${GGML_SOURCE_DIR}/include/*.h" "${GGML_SOURCE_DIR}/src/*.h")
file(GLOB_RECURSE cuda_headers CONFIGURE_DEPENDS "${cuda_src}/*.cuh" "${cuda_src}/*.h" "${cuda_src}/*.hpp")
set(objects)
foreach(unit IN LISTS units)
    file(RELATIVE_PATH relative_unit "${cuda_src}" "${unit}")
    if("${relative_unit}" STREQUAL "ggml-cuda.cu")
        set(max_alloc_adapter_recipe "${CMAKE_CURRENT_LIST_DIR}/build-cuda-max-allocation-adapter.sh")
        set(max_alloc_adapter_patcher "${CMAKE_CURRENT_LIST_DIR}/prepare-cuda-max-allocation-adapter.py")
        foreach(input IN ITEMS "${max_alloc_adapter_recipe}" "${max_alloc_adapter_patcher}"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256")
            if(NOT EXISTS "${input}")
                message(FATAL_ERROR "Missing CUDA max-allocation adapter input ${input}")
            endif()
        endforeach()
        set(adapter_root "${cuda_object_root}/ggml-cuda-max-allocation")
        set(object "${adapter_root}/current/ggml-cuda.cu.o")
        add_custom_command(OUTPUT "${object}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "GGML_SOURCE_DIR=${GGML_SOURCE_DIR}"
                "NVK_CUDA_GPU_ARCH=${NVK_CUDA_GPU_ARCH}"
                "NVK_CUDA_SDK_BIN=${NVK_CUDA_SDK_BIN}"
                "NVML_INCLUDE=${NVML_INCLUDE}"
                "CUBLAS_INCLUDE=${CUBLAS_INCLUDE}"
                "COMPILE_CU_OBJECT=${COMPILE_CU_OBJECT}"
                "ENTRY_CHECKER=${entry_checker}"
                "NVK_CUDA_PTX_FEATURE=${nvk_cuda_ptx_feature}"
                "PTXJIT=${quantize_ptxjit}"
                "MAKE_NVFATBIN=${quantize_make_nvfatbin}"
                "MAX_ALLOC_ADAPTER_OUT=${adapter_root}"
                "${max_alloc_adapter_recipe}" -- ${compile_flags}
            DEPENDS "${unit}" "${max_alloc_adapter_recipe}" "${max_alloc_adapter_patcher}"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256"
                "${COMPILE_CU_OBJECT}" "${entry_checker}" "${quantize_ptxjit}"
                "${quantize_make_nvfatbin}" ${cuda_headers} ${public_headers}
            VERBATIM)
        list(APPEND objects "${object}")
    # The Ampere recipe isolates the Q8 entries from the diagnostic helper.
    # Ada and Blackwell link the complete quantize image in the regular rule.
    elseif("${relative_unit}" STREQUAL "quantize.cu" AND NVK_CUDA_GPU_ARCH STREQUAL "sm_86")
        foreach(input IN ITEMS "${quantize_split_recipe}" "${quantize_split_assembler}"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-registration-abi.txt"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-split-glue.c.in"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256")
            if(NOT EXISTS "${input}")
                message(FATAL_ERROR "Missing quantize split recipe input ${input}")
            endif()
        endforeach()
        set(split_root "${cuda_object_root}/quantize-split")
        set(object "${split_root}/current/quantize.cu.o")
        set(glue_object "${split_root}/current/quantize-split-glue.o")
        add_custom_command(OUTPUT "${object}" "${glue_object}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "GGML_SOURCE_DIR=${GGML_SOURCE_DIR}"
                "NVK_CUDA_GPU_ARCH=${NVK_CUDA_GPU_ARCH}"
                "NVK_CUDA_SDK_BIN=${NVK_CUDA_SDK_BIN}"
                "NVML_INCLUDE=${NVML_INCLUDE}"
                "CUBLAS_INCLUDE=${CUBLAS_INCLUDE}"
                "COMPILE_CU_OBJECT=${COMPILE_CU_OBJECT}"
                "ENTRY_CHECKER=${entry_checker}"
                "NVK_CUDA_PTX_FEATURE=${nvk_cuda_ptx_feature}"
                "PTXJIT=${quantize_ptxjit}"
                "MAKE_NVFATBIN=${quantize_make_nvfatbin}"
                "QUANTIZE_SPLIT_OUT=${split_root}"
                "${quantize_split_recipe}" -- ${compile_flags}
            DEPENDS "${unit}" "${quantize_split_recipe}" "${quantize_split_assembler}"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-registration-abi.txt"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-split-glue.c.in"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256"
                "${COMPILE_CU_OBJECT}" "${entry_checker}" "${quantize_ptxjit}"
                "${quantize_make_nvfatbin}" ${cuda_headers} ${public_headers}
            VERBATIM)
        list(APPEND objects "${object}" "${glue_object}")
    else()
        set(object "${cuda_object_root}/${relative_unit}.o")
        get_filename_component(object_dir "${object}" DIRECTORY)
        set(compile_unit "${unit}")
        if(NVK_CUDA_FA_COMPAT_TILE AND GGML_CUDA_FA AND relative_unit STREQUAL "fattn.cu")
            file(SHA256 "${unit}" fattn_source_sha)
            if(NOT fattn_source_sha STREQUAL "71ff37f3458cca4e36287f945d9969078a331f1465cd10dd95d17345e8024ef6")
                message(FATAL_ERROR "The NVK FA TILE fallback requires pinned b12921 fattn.cu")
            endif()
            set(fa_tile_patch "${CMAKE_CURRENT_LIST_DIR}/fa-compat-tile-fallback.patch")
            file(SHA256 "${fa_tile_patch}" fa_tile_patch_sha)
            if(NOT fa_tile_patch_sha STREQUAL "56206e8c7dc031b0afa3cdf17f7f19829f7b981eff4ba27ee2e75ee020260cad")
                message(FATAL_ERROR "The Ampere/Ada FA TILE fallback patch hash changed without review")
            endif()
            message(STATUS "NVK ${NVK_CUDA_GPU_ARCH} FA TILE fallback: fattn.cu=${fattn_source_sha}, patch=${fa_tile_patch_sha}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${unit}" "${fa_tile_patch}")
            set(fa_tile_dir "${CMAKE_CURRENT_BINARY_DIR}/fa-source/${NVK_CUDA_GPU_ARCH}")
            set(compile_unit "${fa_tile_dir}/fattn.cu")
            add_custom_command(OUTPUT "${compile_unit}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${fa_tile_dir}"
                COMMAND patch -s -F 0 -i "${fa_tile_patch}" -o "${compile_unit}" "${unit}"
                DEPENDS "${unit}" "${fa_tile_patch}"
                VERBATIM)
        elseif(NVK_CUDA_SM120_SOFTMAX_SHARED_LIMIT AND relative_unit STREQUAL "softmax.cu")
            file(SHA256 "${unit}" softmax_sha)
            if(NOT softmax_sha STREQUAL "0270c840801b594dc3920f7a45331f3d9b917cf2e14301a709e7eafb4df22a8b")
                message(FATAL_ERROR "The Softmax shared-memory patch requires b12921 softmax.cu")
            endif()
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${unit}")
            set(softmax_patch "${CMAKE_CURRENT_LIST_DIR}/sm120-softmax-shared-memory.patch")
            set(softmax_dir "${CMAKE_CURRENT_BINARY_DIR}/softmax-source")
            set(compile_unit "${softmax_dir}/softmax.cu")
            add_custom_command(OUTPUT "${compile_unit}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${softmax_dir}"
                COMMAND patch -s -F 0 -i "${softmax_patch}" -o "${compile_unit}" "${unit}"
                DEPENDS "${unit}" "${softmax_patch}"
                VERBATIM)
        endif()
        add_custom_command(OUTPUT "${object}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${object_dir}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "NVK_CUDA_PTX_FEATURE=${nvk_cuda_ptx_feature}"
                "${COMPILE_CU_OBJECT}" "--cuda-gpu-arch=${NVK_CUDA_GPU_ARCH}"
                ${compile_flags} -c "${compile_unit}" -o "${object}"
            DEPENDS "${compile_unit}" "${COMPILE_CU_OBJECT}" "${entry_checker}" ${cuda_headers} ${public_headers} ${arch_inputs}
            VERBATIM)
        list(APPEND objects "${object}")
    endif()
endforeach()

set_source_files_properties(${objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(ggml-cuda MODULE ${objects})
set_target_properties(ggml-cuda PROPERTIES LINKER_LANGUAGE CXX SUFFIX ".dylib"
    PREFIX "lib" OSX_ARCHITECTURES x86_64 BUILD_RPATH "${GGML_BASE_LIBRARY_DIR};${NVK_CUDA_SDK_BIN}")
target_link_options(ggml-cuda PRIVATE "LINKER:-undefined,error")
target_link_libraries(ggml-cuda PRIVATE ggml_base)
foreach(component IN ITEMS cuda cudart cublas cublasLt)
    set(library "${NVK_CUDA_SDK_BIN}/lib${component}.dylib")
    if(NOT EXISTS "${library}")
        message(FATAL_ERROR "Missing native SDK library ${library}")
    endif()
    target_link_libraries(ggml-cuda PRIVATE "${library}")
endforeach()
message(STATUS "Configured strict-link CUDA backend with ${unit_count} upstream translation units")

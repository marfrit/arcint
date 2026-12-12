find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

# patch 0056: the OpenCL expert cache's CPU miss rows against ggml-cpu
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-miss-cpu test-opencl-miss-cpu.cpp ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl-miss-cpu.cpp)
    target_include_directories(test-opencl-miss-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-miss-cpu PRIVATE ggml ggml-base ggml-cpu)
    add_test(NAME test-opencl-miss-cpu COMMAND $<TARGET_FILE:test-opencl-miss-cpu>)
endif()

# patch 0071: the int8 DPAS expert GEMM's device-free pieces (s8 decode against
# ggml's dequantizers, the q8_1-style quantizer, the dispatch rule). The helpers
# are the kernels' own text (kq_i8_ops.inc), prepended to the OpenCL source too.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-kq-i8 test-opencl-kq-i8.cpp)
    target_include_directories(test-opencl-kq-i8 PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels)
    target_link_libraries(test-opencl-kq-i8 PRIVATE ggml-base)
    # the .inc and the two kernel sources as files too: the OpenCL text checks
    # and the assembled program's compile (as load_cl_kernels assembles it)
    target_compile_definitions(test-opencl-kq-i8 PRIVATE
        KQ_I8_INC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/kq_i8_ops.inc"
        KQ_I8_KR_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_kq_i8.cl"
        KQ_I8_WIDE_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_kq_i8_wide.cl"
        KQ_I8_WIDE_ASSEMBLED_PATH="${CMAKE_CURRENT_BINARY_DIR}/kq_i8_wide_assembled.cl"
        KQ_I8_F16_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_kq_f16.cl"
        KQ_I8_ASSEMBLED_PATH="${CMAKE_CURRENT_BINARY_DIR}/kq_i8_assembled.cl"
        KQ_I8_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        KQ_I8_ID2D_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_id_i8_2d.cl")
    add_test(NAME test-opencl-kq-i8 COMMAND $<TARGET_FILE:test-opencl-kq-i8>)
endif()

# patch 0077: the sampled VRAM alias tripwire and the slot-buffer check
# (device-free). Both read the backend's own sources, so the cell and the call
# site cannot drift.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-alias test-opencl-alias.cpp)
    target_include_directories(test-opencl-alias PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-alias PRIVATE
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-alias COMMAND $<TARGET_FILE:test-opencl-alias>)
    set_tests_properties(test-opencl-alias PROPERTIES LABELS unit)
endif()

# the CL error line's breadcrumb (ggml-opencl-cl-error.h, pure) and a text check that
# CL_CHECK prints it and the launch path records it.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-cl-error test-opencl-cl-error.cpp)
    target_include_directories(test-opencl-cl-error PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-cl-error PRIVATE
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-cl-error COMMAND $<TARGET_FILE:test-opencl-cl-error>)
    set_tests_properties(test-opencl-cl-error PROPERTIES LABELS unit)
endif()

# the merged q/k/v matvec's destination. Device-free: a decode-shaped graph through
# ggml_backend_sched + galloc, asserting the three bands of the merged destination are disjoint (and
# printing today's three-node triples, which overlap).
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-qkv-fuse-dst test-opencl-qkv-fuse-dst.cpp)
    target_include_directories(test-opencl-qkv-fuse-dst PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-qkv-fuse-dst PRIVATE ggml ggml-base ggml-cpu)
    target_compile_definitions(test-opencl-qkv-fuse-dst PRIVATE
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-qkv-fuse-dst COMMAND $<TARGET_FILE:test-opencl-qkv-fuse-dst>)
    set_tests_properties(test-opencl-qkv-fuse-dst PROPERTIES LABELS unit)
endif()

# patch 0072: the uniform-work-group rounding rule (ggml-opencl-uniform.h,
# the header the backend includes) and a text check that every launch site with
# a local size rounds its global size before enqueueing.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-workgroups test-opencl-workgroups.cpp)
    target_include_directories(test-opencl-workgroups PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-workgroups PRIVATE
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        GGML_OPENCL_KERNELS_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels"
        GGML_OPENCL_CLANG_CLEAN_PATH="${PROJECT_SOURCE_DIR}/tests/opencl_clang_clean.txt")
    add_test(NAME test-opencl-workgroups COMMAND $<TARGET_FILE:test-opencl-workgroups>)
    # the Adreno build of the same test: GGML_OPENCL_USE_ADRENO_KERNELS makes the
    # rounding helper a no-op (the Adreno class keeps the pin's ragged launches),
    # and the test asserts that in its own build
    add_executable(test-opencl-workgroups-adreno test-opencl-workgroups.cpp)
    target_include_directories(test-opencl-workgroups-adreno PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-workgroups-adreno PRIVATE
        GGML_OPENCL_USE_ADRENO_KERNELS
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        GGML_OPENCL_KERNELS_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels"
        GGML_OPENCL_CLANG_CLEAN_PATH="${PROJECT_SOURCE_DIR}/tests/opencl_clang_clean.txt")
    add_test(NAME test-opencl-workgroups-adreno COMMAND $<TARGET_FILE:test-opencl-workgroups-adreno>)
endif()

# the dense SCALE launch's rounded tail: the element-count bound of the
# kernels and the dispatch that hands it over (device-free replay with a
# bounded dst and a sentinel)
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-scale-tail test-opencl-scale-tail.cpp)
    target_include_directories(test-opencl-scale-tail PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-scale-tail PRIVATE ggml-base)
    target_compile_definitions(test-opencl-scale-tail PRIVATE
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        GGML_OPENCL_SCALE_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/scale.cl")
    add_test(NAME test-opencl-scale-tail COMMAND $<TARGET_FILE:test-opencl-scale-tail>)
    set_tests_properties(test-opencl-scale-tail PROPERTIES LABELS unit)
endif()

# patch 0079: the DG2 + LEO image1d_buffer bound (ggml-opencl-image-limit.h,
# the header the backend includes), the two detection predicates, and a text
# check that the weight-image site and the image pool ask it before creating.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-image-limit test-opencl-image-limit.cpp)
    target_include_directories(test-opencl-image-limit PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-image-limit PRIVATE
        GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-image-limit COMMAND $<TARGET_FILE:test-opencl-image-limit> ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp)
endif()

# the OpenCL device's memory report (ggml-opencl-mem-report.h: the pure rule and the card
# figure's reader on fixture files; ggml-opencl-card-query.h: the fdinfo scan and the xe region
# query on fixture directories) and the backend's wiring. Not gated on GGML_OPENCL: neither header
# has a cl_ call, so a CPU-only build checks the rule too. Device-free.
#
# -DGGML_TEST_MEM_REPORT_RED=ON builds the red form: the test then also asserts today's rule (the
# capacity less the 1 GiB margin, whatever is resident), which fails against the current header.
option(GGML_TEST_MEM_REPORT_RED "Build test-opencl-mem-report as the red proof of today's memory rule" OFF)
add_executable(test-opencl-mem-report test-opencl-mem-report.cpp)
target_include_directories(test-opencl-mem-report PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-mem-report PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
if (GGML_TEST_MEM_REPORT_RED)
    target_compile_definitions(test-opencl-mem-report PRIVATE GGML_TEST_MEM_REPORT_RED)
endif()
add_test(NAME test-opencl-mem-report COMMAND $<TARGET_FILE:test-opencl-mem-report>)
set_tests_properties(test-opencl-mem-report PROPERTIES LABELS unit)

# the generic copy kernels' destination coordinates (ggml-opencl-cpy-coords.h: the divisor
# magic and the carried walk) and the copy dispatch's kernel choice (ggml-opencl-cpy-route.h),
# plus a text audit of the kernels and the dispatch. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-cpy-route test-opencl-cpy-route.cpp)
    target_include_directories(test-opencl-cpy-route PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-cpy-route PRIVATE
        CPY_ROUTE_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        CPY_ROUTE_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/cpy.cl")
    add_test(NAME test-opencl-cpy-route COMMAND $<TARGET_FILE:test-opencl-cpy-route>)
    set_tests_properties(test-opencl-cpy-route PROPERTIES LABELS unit)
    # compiled offline for bmg: the copy loop carries no math.inv (ocl, no GPU; a host
    # without a usable ocloc skips)
    add_test(NAME test-opencl-cpy-ocloc COMMAND
        ${CMAKE_CURRENT_SOURCE_DIR}/test-opencl-cpy-ocloc.sh
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/cpy.cl
        ${CMAKE_CURRENT_BINARY_DIR}/cpy-ocloc)
    set_tests_properties(test-opencl-cpy-ocloc PROPERTIES SKIP_RETURN_CODE 77)
endif()

# the dense q5_0 flat matvec's pass pipeline: a pass loads the qs/qh/d of the pass after it
# and dots the planes the pass before it loaded, with the dot arithmetic pinned line by line
# (device-free text audit of the kernel's source)
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-q5-0-prefetch test-opencl-q5-0-prefetch.cpp)
    target_compile_definitions(test-opencl-q5-0-prefetch PRIVATE
        Q5_0_PREFETCH_KERNEL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mv_q5_0_f32_flat.cl")
    add_test(NAME test-opencl-q5-0-prefetch COMMAND $<TARGET_FILE:test-opencl-q5-0-prefetch>)
    set_tests_properties(test-opencl-q5-0-prefetch PROPERTIES LABELS unit)
    # the same kernel compiled offline for bmg: it builds and spills nothing (ocl, no GPU; a
    # host without a usable ocloc skips)
    add_test(NAME test-opencl-q5-0-prefetch-ocloc COMMAND
        ${CMAKE_CURRENT_SOURCE_DIR}/test-opencl-q5-0-prefetch-ocloc.sh
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mv_q5_0_f32_flat.cl
        ${CMAKE_CURRENT_BINARY_DIR}/q5-0-prefetch-ocloc)
    set_tests_properties(test-opencl-q5-0-prefetch-ocloc PROPERTIES SKIP_RETURN_CODE 77)
endif()

# the GET_ROWS type answer (ggml-opencl-get-rows-route.h) fed the op suite's embedding nodes:
# the bf16 table the dspark drafter stores as markov_w1, the types that answer yes today, and the
# refusals beside them, plus a text audit of supports_op's case and the dispatch's bf16 arm. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-get-rows-route test-opencl-get-rows-route.cpp)
    target_include_directories(test-opencl-get-rows-route PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-get-rows-route PRIVATE ggml-base)
    target_compile_definitions(test-opencl-get-rows-route PRIVATE
        GET_ROWS_ROUTE_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-get-rows-route COMMAND $<TARGET_FILE:test-opencl-get-rows-route>)
    set_tests_properties(test-opencl-get-rows-route PROPERTIES LABELS unit)
endif()

# the DPAS flash-attention prompt kernels' head-size answer (ggml-opencl-fa-dpas-route.h): the
# entry a call's head size takes, which entries the startup builds and which carry the FA_CARRY,
# quantized and GQA decode forms, the kernel's own arithmetic at head 64 and a text audit of the
# build loop and the prompt branch. Device-free.
#
# -DGGML_TEST_FA_DPAS_ROUTE_RED=ON compiles the rule before the head-64 entry: the cell then fails
# on the head-64 pins (the red proof) and stays green on the audits, which read the shipped sources.
option(GGML_TEST_FA_DPAS_ROUTE_RED "Build test-opencl-fa-dpas-route as the red proof of the head-64 DPAS entry" OFF)
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-fa-dpas-route test-opencl-fa-dpas-route.cpp)
    target_include_directories(test-opencl-fa-dpas-route PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_compile_definitions(test-opencl-fa-dpas-route PRIVATE
        FA_DPAS_ROUTE_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        FA_DPAS_ROUTE_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/flash_attn_dpas.cl"
        FA_DPAS_ROUTE_OCLOC_SH_PATH="${CMAKE_CURRENT_SOURCE_DIR}/test-opencl-fa-dpas-ocloc.sh")
    if (GGML_TEST_FA_DPAS_ROUTE_RED)
        target_compile_definitions(test-opencl-fa-dpas-route PRIVATE FA_DPAS_ROUTE_RED)
    endif()
    add_test(NAME test-opencl-fa-dpas-route COMMAND $<TARGET_FILE:test-opencl-fa-dpas-route>)
    set_tests_properties(test-opencl-fa-dpas-route PROPERTIES LABELS unit)
    # the same file compiled offline for bmg-g21 at every head size the rule names, the
    # head-64 variant within its local memory and without a spill (ocloc, no GPU; a host without
    # one skips)
    add_test(NAME test-opencl-fa-dpas-ocloc COMMAND
        ${CMAKE_CURRENT_SOURCE_DIR}/test-opencl-fa-dpas-ocloc.sh
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/flash_attn_dpas.cl
        ${CMAKE_CURRENT_BINARY_DIR}/fa-dpas-ocloc)
    set_tests_properties(test-opencl-fa-dpas-ocloc PROPERTIES SKIP_RETURN_CODE 77 LABELS unit)
endif()

# the two arms that meet on the router's bias add (ggml-opencl-mm-bias.h and ggml-opencl-moe-route.h):
# which one owns the ADD at one token, the alias rule of the fused store, and a text audit of the
# dispatcher. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-moe-arm-order test-opencl-moe-arm-order.cpp)
    target_include_directories(test-opencl-moe-arm-order PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-moe-arm-order PRIVATE ggml-base)
    target_compile_definitions(test-opencl-moe-arm-order PRIVATE
        MOE_ARM_ORDER_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-moe-arm-order COMMAND $<TARGET_FILE:test-opencl-moe-arm-order>)
    set_tests_properties(test-opencl-moe-arm-order PROPERTIES LABELS unit)
endif()

# the moe_bias_glu shape answer (ggml-opencl-moe-bias-glu.h) fed GPT-OSS 20B's node-real chains at a
# decode and a prefill token count, its refusals beside them, and a text audit of the predicate. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-moe-bias-glu-route test-opencl-moe-bias-glu-route.cpp)
    target_include_directories(test-opencl-moe-bias-glu-route PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-moe-bias-glu-route PRIVATE ggml-base)
    target_compile_definitions(test-opencl-moe-bias-glu-route PRIVATE
        MOE_BIAS_GLU_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-moe-bias-glu-route COMMAND $<TARGET_FILE:test-opencl-moe-bias-glu-route>)
    set_tests_properties(test-opencl-moe-bias-glu-route PROPERTIES LABELS unit)
endif()

# the dense MUL_MAT + ADD bias epilogue's shape answer (ggml-opencl-mm-bias.h) fed GPT-OSS 20B's node-real
# decode lines, its refusals beside them, and a text audit of the predicate. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-mm-bias-route test-opencl-mm-bias-route.cpp)
    target_include_directories(test-opencl-mm-bias-route PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-mm-bias-route PRIVATE ggml-base)
    target_compile_definitions(test-opencl-mm-bias-route PRIVATE
        MM_BIAS_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-mm-bias-route COMMAND $<TARGET_FILE:test-opencl-mm-bias-route>)
    set_tests_properties(test-opencl-mm-bias-route PROPERTIES LABELS unit)
endif()

# the GPT-OSS routing tops' shape answer (ggml-opencl-moe-route.h) fed the node-real chain of a decode and
# a prefill token count, its refusals beside them, the argsort's tie rule, the kernel's copied arithmetic and
# a text audit of the predicate and the arm. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-moe-route test-opencl-moe-route.cpp)
    target_include_directories(test-opencl-moe-route PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-moe-route PRIVATE ggml-base)
    target_compile_definitions(test-opencl-moe-route PRIVATE
        MOE_ROUTE_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        MOE_ROUTE_KERNEL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/moe_route.cl")
    add_test(NAME test-opencl-moe-route COMMAND $<TARGET_FILE:test-opencl-moe-route>)
    set_tests_properties(test-opencl-moe-route PROPERTIES LABELS unit)
endif()

# the fused GPT-OSS routing arm's op-level byte compare on a device (-b <device>; without an OpenCL
# device the test prints a skip line and exits 0): the real GPT-OSS router shapes at one token and 20,
# the same chain through the OpenCL node loop with the routing knob off and on, the ids and the weights
# read back and compared byte for byte. The routing knobs are set by the test itself.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-moe-route-bytes test-opencl-moe-route-bytes.cpp)
    target_link_libraries(test-opencl-moe-route-bytes PRIVATE ggml)
    add_test(NAME test-opencl-moe-route-bytes COMMAND $<TARGET_FILE:test-opencl-moe-route-bytes>)
endif()

# the MUL_MAT_ID arm choice (ggml-opencl-mul-mat-id.h) fed GPT-OSS 20B's q5_0 routed experts,
# plus a text audit of the decode kernel, the kernel list and the int8 tile. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-mul-mat-id-q5_0 test-opencl-mul-mat-id-q5_0.cpp)
    target_include_directories(test-opencl-mul-mat-id-q5_0 PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-mul-mat-id-q5_0 PRIVATE ggml-base)
    target_compile_definitions(test-opencl-mul-mat-id-q5_0 PRIVATE
        MM_ID_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        MM_ID_KERNELS_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels")
    add_test(NAME test-opencl-mul-mat-id-q5_0 COMMAND $<TARGET_FILE:test-opencl-mul-mat-id-q5_0>)
    set_tests_properties(test-opencl-mul-mat-id-q5_0 PROPERTIES LABELS unit)
endif()

# the dense Q5_0 MUL_MAT column answer (ggml-opencl-dense-q5-0-columns.h) fed GPT-OSS 20B's
# k=2880 / k=4096 line shapes: which arm serves a multi-column product, and a text audit that the
# tiled GEMM's Q5_0 case asks the rule while the flat matvec keeps its own case. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-dense-q5-0-columns test-opencl-dense-q5-0-columns.cpp)
    target_include_directories(test-opencl-dense-q5-0-columns PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
    target_link_libraries(test-opencl-dense-q5-0-columns PRIVATE ggml-base)
    target_compile_definitions(test-opencl-dense-q5-0-columns PRIVATE
        DENSE_Q5_0_COLUMNS_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-dense-q5-0-columns COMMAND $<TARGET_FILE:test-opencl-dense-q5-0-columns>)
    set_tests_properties(test-opencl-dense-q5-0-columns PROPERTIES LABELS unit)
endif()

# the MoE skip rule (an id of -1 reads no expert and the slot's dst row is zero):
# host-thread replays of kernel_moe_zero_dst's grid, the per-pair matvec's band branch
# and the fused epilogue's arithmetic, plus a text audit of every id-to-expert site and
# of the dispatcher's zero launches. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-moe-skip test-opencl-moe-skip.cpp)
    target_compile_definitions(test-opencl-moe-skip PRIVATE
        MOE_SKIP_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
        MOE_SKIP_KERNELS_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels")
    add_test(NAME test-opencl-moe-skip COMMAND $<TARGET_FILE:test-opencl-moe-skip>)
    set_tests_properties(test-opencl-moe-skip PROPERTIES LABELS unit)
endif()

# the TOPK_MOE expert-group cases (the 10 that fail the op suite): the fused-arm window
# scan over the ggml-built grouped graphs, the fusion_arm() gating audit, and a host
# replay of the unfused chain's group-masked selection against a brute force. Device-free.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-topk-moe-groups test-opencl-topk-moe-groups.cpp)
    target_link_libraries(test-opencl-topk-moe-groups PRIVATE ggml)
    target_compile_definitions(test-opencl-topk-moe-groups PRIVATE
        TOPK_MOE_GROUPS_TEST_SRC_PATH="${PROJECT_SOURCE_DIR}/tests/test-backend-ops.cpp"
        TOPK_MOE_GROUPS_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")
    add_test(NAME test-opencl-topk-moe-groups COMMAND $<TARGET_FILE:test-opencl-topk-moe-groups>)
    set_tests_properties(test-opencl-topk-moe-groups PROPERTIES LABELS unit)
endif()

# patch 0209: q8_0 / q4_0 / f16 / bf16 writes through a view of a non-weights OpenCL tensor (the KV
# cache's stream views in a checkpoint restore). Needs the card: built, not a ctest case; run by name.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-kv-view-write test-opencl-kv-view-write.cpp)
    target_link_libraries(test-opencl-kv-view-write PRIVATE ggml)
endif()

# patch 0240 (its kernel is upstream's kernel_argmax_f32_i32 since 74e7f44; the test is carried by 0242): one DSpark
# Markov step (ARGMAX -> GET_ROWS of markov_w1) as the scheduler places it: one split, no CPU node, the last maximum;
# 0242's direct and refuse modes. Needs the card: built, not a ctest case; run by name.
if (GGML_OPENCL AND NOT GGML_BACKEND_DL)
    add_executable(test-opencl-argmax-sched test-opencl-argmax-sched.cpp)
    target_link_libraries(test-opencl-argmax-sched PRIVATE ggml ggml-base ggml-cpu)
endif()

# patch 0241: the DSpark shortlist pick against the full chain, the ops as dflash.cpp composes them (CPU by
# default, the card with "gpu"). Built, not a ctest case (205 MB of weights a case); run by name.
if (NOT GGML_BACKEND_DL)
    add_executable(test-dspark-shortlist test-dspark-shortlist.cpp)
    target_link_libraries(test-dspark-shortlist PRIVATE ggml ggml-base ggml-cpu)
endif()

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-qwen4-a3b-rule.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
# 0442: the conv-add cell includes ggml-opencl-conv-add.h, which reads ggml-impl.h
target_include_directories(test-llama-archs PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)

llama_build_and_test(test-flash-attn-indexed-bias.cpp LINK ggml)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

# patch 0206: the depth-mix arm's rule (ggml_depth_mix_refuse / ggml_depth_mix_switch)
# on Inkling 2 Mini's own prefill strides, device-free
llama_build_and_test(test-depth-mix.cpp LINK ggml)
target_compile_definitions(test-depth-mix PRIVATE
    DEPTH_MIX_OPENCL_SRC="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")

# 0260: the {SSM_CONV, [RESHAPE], ADD} fusion's rule, its switch and the dispatch's call sites, device-free
llama_build_and_test(test-opencl-conv-add.cpp LINK ggml)
# 0442: T-M computes on the CPU backend
target_link_libraries(test-opencl-conv-add PRIVATE ggml-cpu)
target_include_directories(test-opencl-conv-add PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-conv-add PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp")

# 0282: the conv tail behind the conv + add fusion - its switch mode word, the tail rule on product-built
# graphs, and the dispatch's and the kernel's text, device-free (red until the tail rule is implemented)
llama_build_and_test(test-opencl-conv-tail.cpp LINK ggml)
target_include_directories(test-opencl-conv-tail PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-conv-tail PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_OPENCL_CONV_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/ssm_conv.cl")

# patch 0263: the four Inkling switches read their default - an unset switch is the production
# unit's value, not off - in the pure parse functions of ggml.c and of fa_port_gate.h, device-free
llama_build_and_test(test-inkling-defaults.cpp LINK ggml)

# patch 0274: one text rule for the four Inkling switches - the canonical text, the unknown flag and
# the switch's own functions on it, device-free (red until the parse helper is implemented)
llama_build_and_test(test-inkling-switch-parse.cpp LINK ggml)

# patch 0276 (the Fusionator trace): the knob's rules and the structure-only driver of the writer's path -
# the rules are red until the implementation (0277-0279)
llama_build_and_test(test-ggml-ftrace.cpp LINK ggml)

# patch 0284: the OpenCL backend's fusion catalogue and the state of each fusion in a run, pure (the node loop's
# 19 fusions, their switches and their kernels) - red until the catalogue is written (0286)
llama_build_and_test(test-opencl-fusions.cpp LINK ggml)
target_include_directories(test-opencl-fusions PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)

# 0400: the few-column F16 / BF16 matvec over 9-15 columns - its rule on the served shapes, the planned launches
# through the kernels' indexing, and the dispatch's and the kernels' text, device-free
llama_build_and_test(test-opencl-f16-nc.cpp LINK ggml)
target_include_directories(test-opencl-f16-nc PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-f16-nc PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_OPENCL_MV_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mv_iq_q8_1.cl")

# 0401: the F32 skinny path's GEMV over 9-15 columns - its rule on the served shapes and its edges, the planned
# launch through the kernel's indexing, and the dispatch's and the kernel's text, device-free
llama_build_and_test(test-opencl-f32-nc.cpp LINK ggml)
target_include_directories(test-opencl-f32-nc PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-f32-nc PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_OPENCL_MM_F32_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_f32_f32_l4_lm.cl")

# 0441: the F32 product of K = 16 on its own kernel - its rule on Inkling 2's relative-position table and its edges,
# the planned launch through the kernel's indexing, its bits against the tiled GEMM's, and the dispatch's and the
# kernels' text, device-free
llama_build_and_test(test-opencl-f32-k16.cpp LINK ggml)
target_include_directories(test-opencl-f32-k16 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-f32-k16 PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_OPENCL_MM_F32_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_f32_f32_l4_lm.cl"
    GGML_OPENCL_F32_K16_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mm_f32_f32_k16.cl")

# 0293: the dynamic-tap convolution as one op - its rule on the served graph's shapes and strides, its switch through
# patch 0274's helper, and the model's, the backend's and the kernel's text, device-free (red until 0294)
llama_build_and_test(test-dyn-conv.cpp LINK ggml)
target_compile_definitions(test-dyn-conv PRIVATE
    GGML_DYN_CONV_INKLING_PATH="${PROJECT_SOURCE_DIR}/src/models/inkling2.cpp"
    GGML_DYN_CONV_OPENCL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_DYN_CONV_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/dyn_conv.cl"
    GGML_DYN_CONV_SSM_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/ssm_conv.cl")

# the f16 ADD kernel's rounding rule at a mixed src1 type - the replay of its arithmetic against the
# CPU's f32-add-then-round rule at the suite's shapes, and the kernel's text, device-free
llama_build_and_test(test-opencl-add-f16.cpp LINK ggml)
target_compile_definitions(test-opencl-add-f16 PRIVATE
    GGML_OPENCL_ADD_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/add.cl")

# 0295: every conv site as one op in the direct layout - its rule on the served graph's shapes and strides, the
# switch's mode word, the model's, the backend's and the kernels' text and the card-proven sources' bytes,
# device-free (red until 0296)
llama_build_and_test(test-conv-direct.cpp LINK ggml)
target_compile_definitions(test-conv-direct PRIVATE
    GGML_CONV_DIRECT_INKLING_PATH="${PROJECT_SOURCE_DIR}/src/models/inkling2.cpp"
    GGML_CONV_DIRECT_OPENCL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_CONV_DIRECT_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/conv_direct.cl"
    GGML_CONV_DIRECT_SSM_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/ssm_conv.cl"
    GGML_CONV_DIRECT_DYN_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/dyn_conv.cl"
    GGML_CONV_DIRECT_GRAPH_PATH="${PROJECT_SOURCE_DIR}/src/llama-graph.cpp")

# 0362: the conv state store as one op (C5) - its rule on the served graph's shapes and strides, the switch's mode
# word, the model's, the backend's and the kernel's text and the shared store's and the card-proven kernels' bytes,
# device-free
llama_build_and_test(test-conv-store.cpp LINK ggml)
target_compile_definitions(test-conv-store PRIVATE
    GGML_CONV_STORE_INKLING_PATH="${PROJECT_SOURCE_DIR}/src/models/inkling2.cpp"
    GGML_CONV_STORE_OPENCL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_CONV_STORE_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/conv_store.cl"
    GGML_CONV_STORE_GRAPH_PATH="${PROJECT_SOURCE_DIR}/src/llama-graph.cpp"
    GGML_CONV_STORE_SSM_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/ssm_conv.cl"
    GGML_CONV_STORE_DYN_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/dyn_conv.cl"
    GGML_CONV_STORE_DIRECT_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/conv_direct.cl"
    GGML_CONV_STORE_SET_ROWS_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/set_rows.cl"
    GGML_CONV_STORE_CPY_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/cpy.cl")

# the dense Q5_0 flat matvec's row split (ndst 4 -> 2) - its rule on the decode shapes at a B70's and a B60's
# compute-unit count, the planned launches through the kernel's indexing on the real strides, the one-order argument
# mechanically, and the dispatch's and the kernel's text, device-free (red until the split body is written)
llama_build_and_test(test-opencl-q5-0-ndst.cpp LINK ggml)
target_include_directories(test-opencl-q5-0-ndst PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl)
target_compile_definitions(test-opencl-q5-0-ndst PRIVATE
    GGML_OPENCL_SRC_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/ggml-opencl.cpp"
    GGML_Q5_FLAT_CL_PATH="${PROJECT_SOURCE_DIR}/ggml/src/ggml-opencl/kernels/mul_mv_q5_0_f32_flat.cl")

# qwen4exp_loop: the T=1 stock path, the per-pass cache slots and the loader's contract
llama_build_and_test(test-qwen4exp-loop.cpp)
target_compile_definitions(test-qwen4exp-loop PRIVATE
    QWEN4_LOOP_FIXTURE="${PROJECT_SOURCE_DIR}/tools/qwen4-loop-fixture.py")

# qwen35_loop: the v3 loader contract, the per-pass cache slots and the runtime pass API on the
# dense qwen35 base. No looped graph here; that is the sibling package's test.
llama_build_and_test(test-qwen35-loop.cpp)
target_compile_definitions(test-qwen35-loop PRIVATE
    QWEN35_LOOP_FIXTURE="${PROJECT_SOURCE_DIR}/tools/qwen35-loop-fixture.py")

# the looped trunk of qwen35_loop (entry, cross-pass mixers, per-site rank-axis LoRA gates,
# per-pass state, the MTP tap and the runtime ceiling). Built and run exactly like
# test-qwen35-loop. These FAIL until the looped graph lands - the core package refuses T > 1 -
# so this is the contract, not a green suite.
if (NOT EMSCRIPTEN)
    llama_build_and_test(test-qwen35-loop-graph.cpp)
    target_compile_definitions(test-qwen35-loop-graph PRIVATE
        QWEN35_LOOP_FIXTURE="${PROJECT_SOURCE_DIR}/tools/qwen35-loop-fixture.py")

    # LoopCD-Hidden at the trunk's seam, the vendor's live default, the thinking gate and the
    # two reserved rails. Same fixture generator as the graph test above.
    llama_build_and_test(test-qwen35-loop-cd.cpp)
    target_compile_definitions(test-qwen35-loop-cd PRIVATE
        QWEN35_LOOP_FIXTURE="${PROJECT_SOURCE_DIR}/tools/qwen35-loop-fixture.py")
endif()
llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

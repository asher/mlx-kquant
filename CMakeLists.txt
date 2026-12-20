cmake_minimum_required(VERSION 3.27)

project(mlx_kquant LANGUAGES CXX C)

# mlx is built with NDEBUG, and the extension fails to compile without it
# (src/kquant_metal_internal.h). A single-config generator given no build
# type passes no NDEBUG, so that case builds Release.
get_property(KQ_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT KQ_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()

# ----------------------------- Setup -----------------------------
# C++20: MLX 0.32.5's public headers (device.h, stream.h) use defaulted
# comparison operators, a C++20 feature. Apple Clang accepts them as an
# extension under -std=c++17, but GCC (the Linux toolchain) rejects them, so a
# C++17 standard breaks the Metal-free Linux build. 20 builds cleanly on both.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_SHARED_LIBS "Build extensions as a shared library" ON)
option(KQ_PROBE_KERNELS "Build the probe tiles of kernels under measurement" OFF)

# ----------------------------- Dependencies -----------------------------
# Pick the right interpreter. mlx.extension.CMakeBuild invokes cmake WITHOUT
# forwarding the building interpreter, so CMake's FindPython can otherwise latch
# onto an unrelated system/uv Python that lacks mlx & nanobind (then
# `python -m mlx --cmake-dir` returns empty and find_package(MLX) fails).
# Precedence: an explicit -DPython_EXECUTABLE (e.g. via CMAKE_ARGS) wins; else an
# active virtualenv ($VIRTUAL_ENV); else CMake's normal search.
if(NOT Python_EXECUTABLE AND DEFINED ENV{VIRTUAL_ENV})
  set(Python_EXECUTABLE "$ENV{VIRTUAL_ENV}/bin/python")
endif()
set(Python_FIND_VIRTUALENV FIRST)

find_package(
  Python 3.11
  COMPONENTS Interpreter Development.Module
  REQUIRED)

# nanobind must be the exact version the mlx wheel was built with (pinned in
# [build-system].requires; keep the two in sync). A different version builds
# and links CLEANLY but shares no nanobind ABI domain with mlx.core at
# runtime, so every mlx array crossing the C++/Python boundary fails with
# "incompatible function arguments". Build isolation installs the pin;
# non-isolated dev builds (build_ext --inplace, -e --no-build-isolation) use
# whatever the venv has - guard that path here.
set(KQ_NANOBIND_PIN "3.1.0")
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import nanobind; print(nanobind.__version__)"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE KQ_NANOBIND_FOUND)
if(NOT KQ_NANOBIND_FOUND VERSION_EQUAL KQ_NANOBIND_PIN)
  message(
    FATAL_ERROR
      "nanobind ${KQ_NANOBIND_FOUND} found, but mlx's nanobind ABI requires "
      "exactly ${KQ_NANOBIND_PIN} (a mismatch builds fine and fails at "
      "runtime on every array argument). Fix: pip install nanobind==${KQ_NANOBIND_PIN}"
  )
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE MLX_ROOT)
find_package(MLX CONFIG REQUIRED)

# The mlx wheel exports its Apple frameworks as absolute paths under the
# Xcode that built it; on any other box ld warns that the search path does
# not exist. Rewrite the missing ones to plain -framework links.
get_target_property(_mlx_link mlx INTERFACE_LINK_LIBRARIES)
if(_mlx_link)
  set(_mlx_link_fixed "")
  foreach(_item IN LISTS _mlx_link)
    if(_item MATCHES "^/.*/([A-Za-z0-9_]+)\\.framework$" AND NOT EXISTS "${_item}")
      list(APPEND _mlx_link_fixed "-framework ${CMAKE_MATCH_1}")
    else()
      list(APPEND _mlx_link_fixed "${_item}")
    endif()
  endforeach()
  set_target_properties(mlx PROPERTIES INTERFACE_LINK_LIBRARIES "${_mlx_link_fixed}")
endif()

# NOTE: do NOT splice ${MLX_CXX_FLAGS} into CMAKE_CXX_FLAGS - it is a CMake list
# (-DACCELERATE_NEW_LAPACK;-D_METAL_), and embedding the ';' into the flags
# *string* corrupts every compile command (`/bin/sh: -D_METAL_: command not
# found`). MLXConfig already attaches these as INTERFACE_COMPILE_OPTIONS on the
# imported `mlx` target, so -D_METAL_ propagates correctly to anything that
# links `mlx` (below).

# ----------------------------- gguflib (GGUF parser) -----------------------------
# antirez/gguf-tools single-file GGUF parser, for the C++ kq.load_gguf loader.
# PIN: a ref new enough to define GGUF_TYPE_Q5_0/Q5_1/Q2_K..Q6_K + correct
# K-quant block sizes (older refs only know Q4_0/Q4_1/Q8_0).
include(FetchContent)
FetchContent_Declare(
  gguflib
  GIT_REPOSITORY https://github.com/antirez/gguf-tools/
  GIT_TAG fdfafbed766db0a1e9019b07994cd88f133d1aab
  # The pinned ref only knows GGML types up to BF16 (30); a tensor of any newer
  # codec trips gguf_get_tensor's `>= GGUF_TYPE_COUNT` guard and truncates the
  # tensor list. Teach the parser the post-BF16 type block-geometry (incl. the
  # MXFP4/NVFP4 float codecs MLX has native kernels for). Idempotent; see script.
  PATCH_COMMAND ${CMAKE_COMMAND} -DGGUFLIB_DIR=<SOURCE_DIR>
                -P ${CMAKE_CURRENT_LIST_DIR}/cmake/patch-gguflib.cmake)
FetchContent_MakeAvailable(gguflib)
# The PATCH_COMMAND stamp ignores script edits; re-apply on every configure so
# warm build trees pick them up.
execute_process(COMMAND ${CMAKE_COMMAND} -DGGUFLIB_DIR=${gguflib_SOURCE_DIR}
                        -P ${CMAKE_CURRENT_LIST_DIR}/cmake/patch-gguflib.cmake
                COMMAND_ERROR_IS_FATAL ANY)
add_library(gguflib STATIC ${gguflib_SOURCE_DIR}/fp16.c
                           ${gguflib_SOURCE_DIR}/gguflib.c)
# Hidden visibility so the gguf_* symbols stay LOCAL to whichever image links
# them whole-archive (below) and never interpose / collide at runtime with the
# identically-named gguf_* symbols that libmlx also exports.
set_target_properties(gguflib PROPERTIES POSITION_INDEPENDENT_CODE ON
                                         C_VISIBILITY_PRESET hidden)
# gguflib uses assert() to reject malformed tensor headers (e.g. ndim > 8).
# -DNDEBUG (release builds) would compile those out, leaving out-of-bounds
# reads/writes unguarded when loading untrusted GGUF files. Force NDEBUG off.
target_compile_options(gguflib PRIVATE -UNDEBUG)

# Whole-archive flag for the patched gguflib (used on both linking images below):
# pull all its (hidden) gguf_* objects into the image so they win over libmlx's
# exported copy. Apple ld spells this -force_load; GNU ld / lld use the
# --whole-archive / --no-whole-archive bracket.
if(APPLE)
  set(KQ_WHOLE_ARCHIVE_GGUFLIB "-Wl,-force_load,$<TARGET_FILE:gguflib>")
else()
  set(KQ_WHOLE_ARCHIVE_GGUFLIB
      "-Wl,--whole-archive,$<TARGET_FILE:gguflib>,--no-whole-archive")
endif()

# ----------------------------- C++ library -----------------------------
add_library(mlx_kquant_ext)

target_sources(
  mlx_kquant_ext
  PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src/kquant_codec.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_cpu_decode.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_cpu_encode.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_iq_encode.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_ops.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_dequantize.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_matmul.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_sdpa.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_kda.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_gdn.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_gdp.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_moe_mix.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_dsa_sparse_attn.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_sdpa_sparse_decode.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_vsa.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_sdpa_qk8.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_int8_matmul.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_planar_int8.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_dsa_indexer.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_dsa_qat.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_latent_fp4.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_kvarn.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_moe_glu.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_norm_fused.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_qk_norm_rope.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_matmul_fused.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_matmul_lora.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_matmul_resid.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_qmv_norm.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_conv_nax.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_dense.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_hadamard.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_lora_epilogue.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_hc_glue.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_hc_lowrank.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_cb_caps.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_cb_mark.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_fused_graph.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_route_shed.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_kv_append.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_file_rows.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_skinny_mv.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_gather.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_encode.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_arena.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_event.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_gguf.cpp
         ${CMAKE_CURRENT_LIST_DIR}/src/kquant_device.cpp)

# The IQ CPU encoders must match llama-quantize bit-for-bit on the deterministic
# codecs, so this TU is compiled with FMA contraction off (the float reductions
# in the scale search are contraction-sensitive). Directory-scoped, so it applies
# both to the mlx_kquant_ext library and to the nanobind module that recompiles
# this PUBLIC source.
set_source_files_properties(
  ${CMAKE_CURRENT_LIST_DIR}/src/kquant_iq_encode.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_include_directories(mlx_kquant_ext PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src)
# gguflib include/link are PUBLIC: target_sources above lists the .cpp as PUBLIC,
# so it is also compiled into the `_ext` nanobind module (consumer), which then
# needs gguflib.h on its include path and the gguf_* symbols at link time.
target_include_directories(mlx_kquant_ext PUBLIC ${gguflib_SOURCE_DIR})
target_link_libraries(mlx_kquant_ext PUBLIC mlx)
# Apple: route the CPU matmul's large-M GEMM through Accelerate (engages the
# AMX/SME matrix units). PUBLIC so the nanobind module, which re-compiles the
# PUBLIC sources above, sees the same define and link. Other platforms keep
# the portable threaded-scalar fallback.
if(APPLE)
  target_compile_definitions(mlx_kquant_ext PUBLIC KQ_USE_ACCELERATE)
  target_link_libraries(mlx_kquant_ext PUBLIC "-framework Accelerate")
  # The GPU core count probe (src/kquant_device.cpp) reads the IOKit registry.
  target_link_libraries(mlx_kquant_ext PUBLIC "-framework IOKit"
                                              "-framework CoreFoundation")
endif()
# arm64: NEON-dotprod int8 GEMV kernels for the fused small-M CPU matmul.
# The TU is compiled only on arm64/aarch64 hosts; execution is further gated
# at runtime (KQ_CPU_NEON=0 kill switch; Linux aarch64 hwcap dotprod check).
# Every other target keeps the portable scalar path (the header stubs
# kq_neon_kernel to nullptr when KQ_CPU_NEON_TU is undefined).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  target_sources(mlx_kquant_ext
                 PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src/kquant_cpu_neon.cpp)
  target_compile_definitions(mlx_kquant_ext PUBLIC KQ_CPU_NEON_TU)
  if(NOT APPLE)
    # Linux toolchains may default to an armv8.0 baseline without dotprod;
    # enable it for this one TU - dotprod instructions only execute after the
    # runtime hwcap check passes.
    set_source_files_properties(
      ${CMAKE_CURRENT_LIST_DIR}/src/kquant_cpu_neon.cpp
      PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
  endif()
endif()
# libmlx bundles its OWN (older) gguflib and exports its gguf_* symbols. A plain
# link can bind our gguf_get_tensor()/gguf_open() calls to MLX's copy, whose
# GGUF_TYPE_COUNT predates the MXFP4/NVFP4 float codecs - so a tensor of type
# >= 31 trips its `>= GGUF_TYPE_COUNT` guard and the tensor list silently
# truncates at the first such tensor. Linking our patched gguflib whole-archive
# pulls its objects into this image as hidden-visibility definitions, so every
# gguf_* call resolves in-image to the patched parser instead of to libmlx.
target_link_libraries(mlx_kquant_ext PUBLIC gguflib)
target_link_options(mlx_kquant_ext PRIVATE ${KQ_WHOLE_ARCHIVE_GGUFLIB})

# A probe build carries the probe tiles and reads the levers that select
# them. A release build compiles those levers out. PUBLIC, because the
# sources above are PUBLIC and so are compiled into the Python module too,
# and that copy is the one the bindings call.
if(KQ_PROBE_KERNELS)
  target_compile_definitions(mlx_kquant_ext PUBLIC KQ_PROBE_KERNELS)
endif()

# ----------------------------- Metal library -----------------------------
# The kq_* kernels compiled into a single mlx_kquant.metallib.
# The repo's metal/ dir is searched BEFORE the stock-wheel include tree so the
# repo's kq_*.h + quantized_utils.h (which adds load_vector) win;
# steel/gemm/*, utils.h, etc. fall through to the stock wheel headers.
if(MLX_BUILD_METAL)
  # Probe tiles are measured against the shipped ones and stay out of a
  # release metallib.
  set(KQ_PROBE_METAL_SOURCES "")
  if(KQ_PROBE_KERNELS)
    list(APPEND KQ_PROBE_METAL_SOURCES
         ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized_nax_epi_probe.metal)
  endif()
  # The .air files have no depfile. An edit of a kq header retriggers them
  # through this list, and a change of the mlx install, whose kernel headers
  # most sources include, through KQ_MLX_STAMP below.
  file(GLOB KQ_METAL_KERNEL_HEADERS CONFIGURE_DEPENDS
       ${CMAKE_CURRENT_LIST_DIR}/metal/mlx/backend/metal/kernels/*.h)
  set(KQ_METAL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_dense_rows.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized_nax_epi.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized_nax_lora.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized_nax_resid.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_conv_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_quantized_encode.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_sdpa.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_sdpa_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_kda_chunk_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_gdn_chunk_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_gdp_chunk_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_gdn_decode_slotted.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_kda_conv.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_mix.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_hc_ext.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_dsa_sparse_attn.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_qsa_mqa_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_sdpa_sparse_decode.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_vsa_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_vsa_pool.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_sdpa_qk8_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_int8_gemm_nax.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_int8_quant.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_planar_int8.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_dsa_indexer.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_dsa_indexer_mma.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_dsa_qat.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_latent_fp4.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_kvarn.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_glu.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_glu_kq.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_glu_kq_os.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_qf.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_qf_os.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_tile.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_store.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_moe_store_seg.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_norm_fused.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_qmv_norm.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_qk_norm_rope.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_hadamard.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_lora_epilogue.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_hc_glue.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_hc_lowrank.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_route_shed.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_kv_append.metal
    ${CMAKE_CURRENT_LIST_DIR}/metal/kq_skinny_mv.metal
    ${KQ_PROBE_METAL_SOURCES})

  # The flags of mlx_build_metallib. That macro compiles every source in one
  # metal call, on one core. Here each source compiles to its own .air, so the
  # build runs them in parallel, and one metal call links them in list order.
  set(KQ_METAL_FLAGS "")
  foreach(dir ${CMAKE_CURRENT_LIST_DIR}/metal ${MLX_INCLUDE_DIRS})
    list(APPEND KQ_METAL_FLAGS -I${dir})
  endforeach()
  list(APPEND KQ_METAL_FLAGS -Wall -Wextra -fno-fast-math
       -Wno-c++17-extensions -Wmetal-addr-spaces)
  if(MLX_METAL_DEBUG)
    list(APPEND KQ_METAL_FLAGS -gline-tables-only -frecord-sources)
  endif()

  set(KQ_AIR_DIR ${CMAKE_CURRENT_BINARY_DIR}/kq_air)
  file(MAKE_DIRECTORY ${KQ_AIR_DIR})
  # Every build configures first. The stamp holds mlx's include dirs and a
  # hash of version.h and each Metal kernel header, and is rewritten only
  # when they change, so any change of the mlx install recompiles every .air
  # whatever the file times are.
  set(KQ_MLX_STAMP ${KQ_AIR_DIR}/mlx-headers.stamp)
  set(kq_stamp "${MLX_INCLUDE_DIRS}\n")
  foreach(dir ${MLX_INCLUDE_DIRS})
    file(GLOB_RECURSE kq_mlx_headers
         ${dir}/mlx/backend/metal/kernels/*.h ${dir}/mlx/version.h)
    list(SORT kq_mlx_headers)
    foreach(h ${kq_mlx_headers})
      file(SHA256 ${h} kq_hash)
      string(APPEND kq_stamp "${kq_hash} ${h}\n")
    endforeach()
  endforeach()
  set(kq_stamp_old "")
  if(EXISTS ${KQ_MLX_STAMP})
    file(READ ${KQ_MLX_STAMP} kq_stamp_old)
  endif()
  if(NOT kq_stamp_old STREQUAL kq_stamp)
    file(WRITE ${KQ_MLX_STAMP} "${kq_stamp}")
  endif()
  set(KQ_AIR_FILES "")
  foreach(src ${KQ_METAL_SOURCES})
    get_filename_component(name ${src} NAME_WE)
    set(air ${KQ_AIR_DIR}/${name}.air)
    add_custom_command(
      OUTPUT ${air}
      COMMAND xcrun -sdk macosx metal ${KQ_METAL_FLAGS} -c ${src} -o ${air}
      DEPENDS ${src} ${KQ_METAL_KERNEL_HEADERS} ${KQ_MLX_STAMP}
      COMMENT "Compiling ${name}.metal"
      VERBATIM)
    list(APPEND KQ_AIR_FILES ${air})
  endforeach()

  set(KQ_METALLIB ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/mlx_kquant.metallib)
  add_custom_command(
    OUTPUT ${KQ_METALLIB}
    COMMAND xcrun -sdk macosx metal ${KQ_AIR_FILES} -o ${KQ_METALLIB}
    DEPENDS ${KQ_AIR_FILES}
    COMMENT "Linking mlx_kquant.metallib"
    VERBATIM)
  add_custom_target(mlx_kquant_metallib DEPENDS ${KQ_METALLIB})

  add_dependencies(mlx_kquant_ext mlx_kquant_metallib)
endif()

# ----------------------------- Python bindings -----------------------------
nanobind_add_module(
  _ext
  NB_STATIC
  STABLE_ABI
  LTO
  NOMINSIZE
  NB_DOMAIN
  mlx
  ${CMAKE_CURRENT_LIST_DIR}/bindings.cpp)
target_link_libraries(_ext PRIVATE mlx_kquant_ext)
# kquant_gguf.cpp is a PUBLIC source (above), so it is also compiled into this
# module and the LTO link keeps its own gguf_* references - force_load the
# patched gguflib here too so they don't fall back to libmlx's exported copy
# (see the mlx_kquant_ext force_load note for the full rationale).
target_link_libraries(_ext PRIVATE gguflib)
target_link_options(_ext PRIVATE ${KQ_WHOLE_ARCHIVE_GGUFLIB})

if(BUILD_SHARED_LIBS)
  if(APPLE)
    # @loader_path finds the co-located libmlx_kquant_ext.dylib (same package
    # dir); the second rpath resolves @rpath/libmlx.dylib against the *user's*
    # installed mlx wheel at runtime. _ext.so lives in site-packages/mlx_kquant/,
    # libmlx in site-packages/mlx/lib/, so ../mlx/lib reaches it. (The absolute
    # build-tree rpath MLXConfig adds works only on the build machine; this is
    # what makes a redistributed wheel find the ABI-pinned mlx==0.32.5. delocate
    # must therefore *exclude* libmlx from vendoring - see [tool.cibuildwheel].)
    target_link_options(_ext PRIVATE -Wl,-rpath,@loader_path)
    target_link_options(_ext PRIVATE -Wl,-rpath,@loader_path/../mlx/lib)
  else()
    # ELF equivalent of @loader_path: $ORIGIN is the dir of _ext.so. The
    # co-located libmlx_kquant_ext.so sits beside it; ../mlx/lib reaches the
    # user's installed mlx wheel's libmlx.so (auditwheel must *exclude* libmlx.so
    # from vendoring, mirroring the macOS delocate exclude).
    target_link_options(_ext PRIVATE "-Wl,-rpath,\$ORIGIN")
    target_link_options(_ext PRIVATE "-Wl,-rpath,\$ORIGIN/../mlx/lib")
  endif()
endif()

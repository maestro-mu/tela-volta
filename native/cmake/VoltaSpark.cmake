set(_h3 "${TELA_VOLTA_FMHA_ROOT}/flash-attention-v100/kernel/h3")
set(_generated "${CMAKE_CURRENT_BINARY_DIR}/spark")
file(MAKE_DIRECTORY "${_generated}")
file(READ "${_h3}/default_fmha.h" _entry)
file(READ "${_h3}/fmha.h" _kernel)
# A separate template name keeps the unmodified Dense instantiations ODR-safe.
string(REPLACE "H3FMHA" "H3SparkFMHA" _entry "${_entry}")
string(REPLACE "H3FMHA" "H3SparkFMHA" _kernel "${_kernel}")
string(REPLACE "SharedStorage& shared_storage) {" "SharedStorage& shared_storage, int2 coord) {" _kernel "${_kernel}")
string(REPLACE "threadblock_idx = blockIdx.x" "threadblock_idx = coord.x" _kernel "${_kernel}")
string(REPLACE "group = blockIdx.y" "group = coord.y" _kernel "${_kernel}")
string(REPLACE "for (int key_tile = 0;" [=[static_assert(Sparse);
      __shared__ int cached[512];
      for (int i = thread_id(); i < key_tiles; i += 128)
        cached[i] = params.block_indices[block_row * params.blocks + i];
      __syncthreads();
      for (int key_tile = 0;]=] _kernel "${_kernel}")
string(REGEX REPLACE "Sparse [?] params[.]block_indices[^]]+[]][ \n\r]+: key_tile" "cached[key_tile]" _kernel "${_kernel}")
string(REPLACE "MM0::B2bGemm::accumToSmem" "::tela::attn::compat::pv::multiply(accum, 0x1p15f);
        MM0::B2bGemm::accumToSmem" _kernel "${_kernel}")
string(REPLACE "epilogue(rescale, dest_iter, accum_o);" "::tela::attn::compat::pv::multiply(accum_o, 0x1p-15f);
        epilogue(rescale, dest_iter, accum_o);" _kernel "${_kernel}")
foreach(_required "cached[key_tile]" "int2 coord" "pv::multiply(accum, 0x1p15f)" "pv::multiply(accum_o, 0x1p-15f)")
  string(FIND "${_kernel}" "${_required}" _position)
  if(_position EQUAL -1)
    message(FATAL_ERROR "Missing SM70 Spark adaptation: ${_required}")
  endif()
endforeach()
file(CONFIGURE OUTPUT "${_generated}/fmha.h" CONTENT "@_kernel@" @ONLY)
file(CONFIGURE OUTPUT "${_generated}/entry.h" CONTENT "@_entry@" @ONLY)

target_include_directories(tela_kernels SYSTEM PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_sources(tela_kernels PRIVATE src/kernels/attn/compat/sparse.cu src/kernels/attn/spark/ordering.cpp)
target_link_libraries(tela_kernels PUBLIC CUDA::cublas)

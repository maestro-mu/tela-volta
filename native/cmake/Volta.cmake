add_library(tela_volta STATIC
  src/gpu/profile.cpp
  src/gpu/capability.cpp
  src/kernels/linear/blas.cpp
  src/kernels/linear/compat/a16.cu
  src/kernels/norm/f32.cu
  src/kernels/norm/norm.cu
  src/kernels/common/l2.cu
  src/models/common/vram.cpp
  src/models/common/checkpoint.cpp
)
target_include_directories(tela_volta SYSTEM PRIVATE third_party)
target_compile_definitions(tela_volta PRIVATE TELA_VOLTA_FOUNDATION=1)
target_link_libraries(tela_volta PUBLIC tela_core CUDA::cublasLt)
if(NOT MSVC)
  target_compile_options(tela_volta PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
endif()
add_library(tela_volta_nn STATIC
  src/nn/bounds.cpp
  src/nn/norm_layer.cpp
  src/nn/f32/linear.cpp
  src/nn/f32/norm.cpp
  src/nn/f32/mlp.cpp
)
target_link_libraries(tela_volta_nn PUBLIC tela_volta)
tela_apply_warnings(tela_volta_nn)
set(TELA_VOLTA_FMHA_ROOT "" CACHE PATH "Pinned 1Cat H3 kernel checkout (optional full D128 leaf)")
set(TELA_VOLTA_CUTLASS_ROOT "" CACHE PATH "Pinned CUTLASS v4.4.2 checkout for Volta FMHA")
if(NOT TELA_VOLTA_FMHA_ROOT OR NOT TELA_VOLTA_CUTLASS_ROOT)
  message(FATAL_ERROR "SM70 native T2VA requires both pinned TELA_VOLTA_FMHA_ROOT and TELA_VOLTA_CUTLASS_ROOT; see docs/SM70.md")
endif()
if(TELA_VOLTA_FMHA_ROOT OR TELA_VOLTA_CUTLASS_ROOT)
  include(cmake/VoltaDense.cmake)
  target_compile_definitions(tela_volta PRIVATE TELA_VOLTA_DIT=1)
  add_library(tela_volta_dit STATIC
    src/models/common/graph.cpp
    src/models/h3/dense.cpp
    src/models/h3/trajectory.cpp
    src/models/h3/dit_linears.cpp
    src/models/h3/dit_store.cpp
    src/models/h3/dit_fp32.cpp
    src/models/h3/dit_render_fp32.cpp
    src/models/h3/dit_io.cpp
    src/models/h3/dit_step.cpp
    src/models/h3/timestep.cpp
    src/models/h3/layout.cpp
    src/models/h3/checkpoint.cpp
    src/models/h3/kernels/dit_embed.cu
    src/models/common/sampler.cu
  )
  target_link_libraries(tela_volta_dit PUBLIC tela_volta_nn)
  add_library(tela_volta_text STATIC
    src/models/qwen3vl/qwen3vl_config.cpp
    src/models/qwen3vl/embedding.cpp
    src/models/qwen3vl/vision_weights.cpp
    src/models/qwen3vl/vision_f32.cpp
    src/models/qwen3vl/kernels/vision.cu
    src/models/qwen3vl/f32.cpp
    src/models/qwen3vl/qwen3vl_tokens.cpp
    src/models/common/tokenizer.cpp
    src/models/common/tokenizer_load.cpp
    src/models/h3/prompt_format.cpp
  )
  target_link_libraries(tela_volta_text PUBLIC tela_volta_nn)
  target_include_directories(tela_volta_text SYSTEM PRIVATE third_party)
  tela_apply_warnings(tela_volta_text)
  add_executable(tela-volta-text apps/volta/text.cpp)
  target_link_libraries(tela-volta-text PRIVATE tela_volta_text)
  tela_apply_warnings(tela-volta-text)
  tela_apply_warnings(tela_volta_dit)
endif()
tela_apply_warnings(tela_volta)
if(TARGET tela_volta_dit)
  add_executable(tela-volta-trajectory apps/volta/trajectory.cpp)
  target_link_libraries(tela-volta-trajectory PRIVATE tela_volta_dit)
  target_include_directories(tela-volta-trajectory SYSTEM PRIVATE third_party)
  tela_apply_warnings(tela-volta-trajectory)
endif()
add_library(tela_volta_codecs STATIC
  src/kernels/conv/conv1d.cpp
  src/kernels/conv/conv1d.cu
  src/models/h3/audio_vae.cpp
  src/models/h3/audio_vae_weights.cpp
  src/models/h3/kernels/audio_vae_kernels.cu
)
target_link_libraries(tela_volta_codecs PUBLIC tela_volta_nn)
tela_apply_warnings(tela_volta_codecs)
if(TARGET tela_volta_dit)
  target_sources(tela_volta_codecs PRIVATE
    src/kernels/conv/prepare.cu
    src/kernels/conv/packing.cu
    src/kernels/conv/compat/leaf.cu
    src/models/h3/video_vae_encode.cpp
    src/models/h3/kernels/video_vae_patch.cu
    src/models/h3/video_vae_blend.cpp
    src/models/h3/video_vae_fp16.cpp
    src/models/common/tile.cpp
  )
  add_executable(tela-volta-codecs apps/volta/codecs.cpp)
  target_link_libraries(tela-volta-codecs PRIVATE tela_volta_codecs)
  tela_apply_warnings(tela-volta-codecs)
endif()
if(TELA_TESTS)
  enable_testing()
  foreach(_test contract a16)
    add_executable(test_volta_${_test} tests/volta/${_test}.cpp)
    target_include_directories(test_volta_${_test} PRIVATE tests)
    target_include_directories(test_volta_${_test} SYSTEM PRIVATE third_party)
    target_link_libraries(test_volta_${_test} PRIVATE tela_volta)
    tela_apply_warnings(test_volta_${_test})
    add_test(NAME volta_${_test} COMMAND test_volta_${_test})
  endforeach()
  set_tests_properties(volta_contract PROPERTIES LABELS cpu)
  set_tests_properties(volta_a16 PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
  if(TELA_VOLTA_FMHA_ROOT)
    add_executable(test_volta_vision_tokens tests/volta/vision_tokens.cpp)
    target_include_directories(test_volta_vision_tokens PRIVATE tests)
    target_link_libraries(test_volta_vision_tokens PRIVATE tela_volta_text)
    tela_apply_warnings(test_volta_vision_tokens)
    add_test(NAME volta_vision_tokens COMMAND test_volta_vision_tokens
      "${CMAKE_CURRENT_SOURCE_DIR}/assets/qwen2-tokenizer"
      "${CMAKE_CURRENT_SOURCE_DIR}/../docs/volta/ref2va/evidence/phase-3b.3-3/prompt.txt")
    set_tests_properties(volta_vision_tokens PROPERTIES LABELS cpu)

    add_executable(test_volta_vision tests/volta/vision.cpp)
    target_include_directories(test_volta_vision PRIVATE tests)
    target_link_libraries(test_volta_vision PRIVATE tela_volta_text)
    tela_apply_warnings(test_volta_vision)
    if(NOT MSVC)
      target_compile_options(test_volta_vision PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME volta_vision COMMAND test_volta_vision)
    set_tests_properties(volta_vision PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)

    add_executable(test_volta_text tests/volta/text.cpp)
    target_include_directories(test_volta_text PRIVATE tests)
    target_link_libraries(test_volta_text PRIVATE tela_volta_text)
    tela_apply_warnings(test_volta_text)
    add_test(NAME volta_text COMMAND test_volta_text)
    set_tests_properties(volta_text PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_video_ops tests/volta/video_ops.cpp)
    target_include_directories(test_volta_video_ops PRIVATE tests)
    target_link_libraries(test_volta_video_ops PRIVATE tela_volta_codecs)
    tela_apply_warnings(test_volta_video_ops)
    add_test(NAME volta_video_ops COMMAND test_volta_video_ops)
    set_tests_properties(volta_video_ops PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)

    add_executable(test_kernels_conv_prepare tests/l0/kernels_conv_prepare.cpp)
    add_executable(test_volta_encoder_conv tests/volta/encoder_conv.cpp)
    foreach(_test kernels_conv_prepare volta_encoder_conv)
      target_include_directories(test_${_test} PRIVATE tests)
      target_include_directories(test_${_test} SYSTEM PRIVATE third_party)
      target_link_libraries(test_${_test} PRIVATE tela_volta_codecs)
      tela_apply_warnings(test_${_test})
      if(NOT MSVC)
        target_compile_options(test_${_test} PRIVATE -fno-fast-math -ffp-contract=off)
      endif()
    endforeach()
    add_test(NAME kernels_conv_prepare COMMAND test_kernels_conv_prepare)
    add_test(NAME volta_encoder_conv COMMAND test_volta_encoder_conv small)
    set_tests_properties(kernels_conv_prepare volta_encoder_conv PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
    add_test(NAME volta_encoder_shapes COMMAND test_volta_encoder_conv)
    set_tests_properties(volta_encoder_shapes PROPERTIES LABELS "l1;volta" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)

    add_executable(test_volta_video_encoder tests/volta/video_encoder.cpp)
    target_include_directories(test_volta_video_encoder PRIVATE tests)
    target_link_libraries(test_volta_video_encoder PRIVATE tela_volta_codecs)
    tela_apply_warnings(test_volta_video_encoder)

    add_executable(test_volta_video_plan tests/volta/video_plan.cpp)
    target_include_directories(test_volta_video_plan PRIVATE tests)
    target_link_libraries(test_volta_video_plan PRIVATE tela_volta_codecs)
    tela_apply_warnings(test_volta_video_plan)
    add_test(NAME volta_video_plan COMMAND test_volta_video_plan)
    set_tests_properties(volta_video_plan PROPERTIES LABELS cpu)
    add_executable(test_volta_component tests/volta/component.cpp)
    target_include_directories(test_volta_component PRIVATE tests)
    target_link_libraries(test_volta_component PRIVATE tela_volta)
    tela_apply_warnings(test_volta_component)
    add_test(NAME volta_component COMMAND test_volta_component)
    set_tests_properties(volta_component PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_trajectory_repeat tests/volta/trajectory_repeat.cpp)
    target_include_directories(test_volta_trajectory_repeat PRIVATE tests)
    target_link_libraries(test_volta_trajectory_repeat PRIVATE tela_volta_dit)
    tela_apply_warnings(test_volta_trajectory_repeat)
    add_executable(test_volta_trajectory_api tests/volta/trajectory_api.cpp)
    target_include_directories(test_volta_trajectory_api PRIVATE tests)
    target_link_libraries(test_volta_trajectory_api PRIVATE tela_volta_dit)
    tela_apply_warnings(test_volta_trajectory_api)
    add_executable(test_volta_ref2va tests/volta/ref2va.cpp)
    target_include_directories(test_volta_ref2va PRIVATE tests)
    target_link_libraries(test_volta_ref2va PRIVATE tela_volta_dit)
    tela_apply_warnings(test_volta_ref2va)
    add_test(NAME volta_ref2va COMMAND test_volta_ref2va)
    set_tests_properties(volta_ref2va PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_trajectory tests/volta/trajectory.cpp)
    target_include_directories(test_volta_trajectory PRIVATE tests)
    target_link_libraries(test_volta_trajectory PRIVATE tela_volta_dit)
    tela_apply_warnings(test_volta_trajectory)
    add_test(NAME volta_trajectory COMMAND test_volta_trajectory)
    set_tests_properties(volta_trajectory PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_integration tests/volta/integration.cpp)
    target_include_directories(test_volta_integration PRIVATE tests)
    target_link_libraries(test_volta_integration PRIVATE tela_volta_dit)
    tela_apply_warnings(test_volta_integration)
    add_test(NAME volta_integration COMMAND test_volta_integration)
    set_tests_properties(volta_integration PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
  endif()
endif()
if(TARGET tela_volta_dit)
  include(cmake/VoltaPipeline.cmake)
endif()
message(STATUS "Volta: native Dense pipeline with FP32 text/DiT and native video/audio codecs")

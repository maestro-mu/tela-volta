target_link_libraries(test_volta_contract PRIVATE tela_engine)
tela_add_test(cpu volta_vision_tokens tests/volta/vision_tokens.cpp tela_h3_pipeline
  ARGS "${PROJECT_SOURCE_DIR}/assets/qwen2-tokenizer"
       "${PROJECT_SOURCE_DIR}/../docs/volta/ref2va/evidence/phase-3b.3-3/prompt.txt")
tela_add_test(cpu volta_video_plan tests/volta/video_plan.cpp tela_h3_video_vae tela_h3_audio_vae)

tela_add_test(l0 volta_a16 tests/volta/a16.cpp tela_kernels)
tela_add_test(l0 volta_component tests/volta/component.cpp tela_kernels)
tela_add_test(l0 volta_vision tests/volta/vision.cpp tela_qwen3vl)
tela_add_test(l0 volta_text tests/volta/text.cpp tela_qwen3vl)
tela_add_test(l0 volta_video_ops tests/volta/video_ops.cpp tela_h3_video_vae tela_h3_audio_vae)
tela_add_test(l0 volta_encoder_conv tests/volta/encoder_conv.cpp tela_h3_video_vae ARGS small)
add_test(NAME volta_encoder_shapes COMMAND test_volta_encoder_conv)
set_tests_properties(volta_encoder_shapes PROPERTIES LABELS "l1;volta" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
tela_add_test(l0 volta_ref2va tests/volta/ref2va.cpp tela_h3_dit)
tela_add_test(l0 volta_trajectory tests/volta/trajectory.cpp tela_h3_dit)
tela_add_test(l0 volta_integration tests/volta/integration.cpp tela_h3_dit)

tela_add_test(manual volta_video_encoder tests/volta/video_encoder.cpp tela_h3_video_vae)
tela_add_test(manual volta_trajectory_repeat tests/volta/trajectory_repeat.cpp tela_h3_dit)
tela_add_test(manual volta_trajectory_api tests/volta/trajectory_api.cpp tela_h3_dit)
tela_add_test(manual volta_ref2va_request tests/volta/ref2va_request.cpp tela_h3_pipeline)
tela_add_test(manual volta_ref2va_api tests/volta/ref2va_api.cpp tela tela_h3_pipeline)
tela_add_test(manual volta_pipeline tests/volta/pipeline.cpp tela tela_h3_pipeline)

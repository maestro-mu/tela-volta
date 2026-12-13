target_compile_definitions(tela_volta PRIVATE TELA_VOLTA_PIPELINE=1)
add_library(tela_volta_pipeline STATIC
  src/engine/options.cpp
  src/engine/banner.cpp
  src/engine/media.cpp
  src/engine/inpaint.cpp
  src/plan/options.cpp
  src/models/common/fit.cpp
  src/models/common/resample.cpp
  src/models/h3/options.cpp
  src/models/h3/tokenizer_path.cpp
  src/models/h3/geometry.cpp
  src/models/h3/pack.cpp
  src/models/h3/dit_window_request.cpp
  src/models/h3/audio_splice.cpp
  src/models/h3/request.cpp
  src/models/h3/cache.cpp
  src/models/h3/codecs_fp32.cpp
  src/models/h3/sheets.cpp
  src/models/common/blob_store.cpp
  src/models/common/quantize_cache.cpp
  src/models/h3/refmod.cpp
  src/models/h3/codecopsd.cpp
  src/models/h3/pipeline/inputs.cpp
  src/models/h3/pipeline/volta.cpp
  src/models/h3/pipeline_dense.cpp
)
target_include_directories(tela_volta_pipeline SYSTEM PRIVATE third_party)
target_compile_definitions(tela_volta_pipeline PRIVATE TELA_STATIC TELA_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
target_link_libraries(tela_volta_pipeline PUBLIC tela_volta_text tela_volta_codecs tela_volta_dit)
tela_apply_warnings(tela_volta_pipeline)

foreach(_target tela_engine tela)
  if(_target STREQUAL "tela")
    add_library(${_target} SHARED src/engine/engine.cpp src/engine/registry.cpp src/engine/c_api.cpp)
    target_compile_definitions(${_target} PRIVATE TELA_BUILDING_SHARED)
    set_target_properties(${_target} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
    if(UNIX AND NOT APPLE)
      file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tela.map" "{\n  global: tela_*;\n  local: *;\n};\n")
      target_link_options(${_target} PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tela.map" "-Wl,--no-undefined")
    endif()
  else()
    add_library(${_target} STATIC src/engine/engine.cpp src/engine/registry.cpp src/engine/c_api.cpp)
    target_compile_definitions(${_target} PUBLIC TELA_STATIC)
  endif()
  target_compile_definitions(${_target} PRIVATE TELA_H3_ONLY=1)
  target_link_libraries(${_target} PRIVATE tela_volta_pipeline)
  target_include_directories(${_target} PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
  tela_apply_warnings(${_target})
endforeach()

add_executable(tela-cli
  apps/tela/main.cpp
  apps/tela/render_spec.cpp
  apps/tela/render.cpp
  apps/tela/quantize.cpp
  apps/tela/refmod.cpp
  apps/tela/serve/jobs.cpp
  apps/tela/serve/routes.cpp
  apps/tela/serve/http.cpp
  apps/tela/preview.cpp
)
set_target_properties(tela-cli PROPERTIES OUTPUT_NAME tela)
if(UNIX AND NOT APPLE)
  set_target_properties(tela-cli PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
endif()
target_include_directories(tela-cli PRIVATE apps/tela)
target_include_directories(tela-cli SYSTEM PRIVATE third_party)
target_link_libraries(tela-cli PRIVATE tela_engine httplib::httplib tela_volta_pipeline)
if(MSVC)
  target_sources(tela-cli PRIVATE apps/tela/tela.manifest)
endif()
tela_apply_warnings(tela-cli)
install(TARGETS tela-cli RUNTIME DESTINATION bin)
install(TARGETS tela RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(DIRECTORY include/tela DESTINATION include)
install(DIRECTORY assets/ DESTINATION assets)
install(DIRECTORY presets/ DESTINATION presets)
install(FILES "${PROJECT_SOURCE_DIR}/../LICENSE" "${PROJECT_SOURCE_DIR}/../THIRD_PARTY_NOTICES.txt"
  DESTINATION share/tela/licenses)
install(DIRECTORY "${CMAKE_BINARY_DIR}/notices/" DESTINATION share/tela/licenses)

if(TELA_TESTS)
  target_link_libraries(test_volta_contract PRIVATE tela_engine tela_volta_pipeline)
  foreach(_test sampler_oracle text_precision text_states layout_regroup model_modulation engine_pack engine_request engine_cache model_blob_store engine_geometry)
    add_executable(test_${_test} tests/cpu/${_test}.cpp)
    target_include_directories(test_${_test} PRIVATE tests)
    target_include_directories(test_${_test} SYSTEM PRIVATE third_party)
    target_link_libraries(test_${_test} PRIVATE tela_volta_pipeline)
    tela_apply_warnings(test_${_test})
    add_test(NAME ${_test} COMMAND test_${_test})
    set_tests_properties(${_test} PROPERTIES LABELS cpu)
  endforeach()
  add_executable(test_volta_ref2va_request tests/volta/ref2va_request.cpp)
  target_include_directories(test_volta_ref2va_request PRIVATE tests)
  target_link_libraries(test_volta_ref2va_request PRIVATE tela_volta_pipeline)
  tela_apply_warnings(test_volta_ref2va_request)
  add_executable(test_volta_ref2va_api tests/volta/ref2va_api.cpp)
  target_include_directories(test_volta_ref2va_api PRIVATE tests)
  target_link_libraries(test_volta_ref2va_api PRIVATE tela tela_volta_pipeline)
  tela_apply_warnings(test_volta_ref2va_api)
  add_executable(test_volta_pipeline tests/volta/pipeline.cpp)
  target_include_directories(test_volta_pipeline PRIVATE tests)
  target_link_libraries(test_volta_pipeline PRIVATE tela tela_volta_pipeline)
  tela_apply_warnings(test_volta_pipeline)
endif()

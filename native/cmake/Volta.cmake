add_executable(tela-volta-text apps/volta/text.cpp)
target_link_libraries(tela-volta-text PRIVATE tela_h3_pipeline)
tela_apply_warnings(tela-volta-text)

add_executable(tela-volta-trajectory apps/volta/trajectory.cpp)
target_link_libraries(tela-volta-trajectory PRIVATE tela_h3_dit)
target_include_directories(tela-volta-trajectory SYSTEM PRIVATE third_party)
tela_apply_warnings(tela-volta-trajectory)

add_executable(tela-volta-codecs apps/volta/codecs.cpp)
target_link_libraries(tela-volta-codecs PRIVATE tela_h3_video_vae tela_h3_audio_vae)
tela_apply_warnings(tela-volta-codecs)

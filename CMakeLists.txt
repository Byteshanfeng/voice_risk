cmake_minimum_required(VERSION 3.20)
project(voice_risk_mvp LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "")
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "")
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "")
if(APPLE)
  set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "")
endif()
if(MSVC)
  add_compile_options(/utf-8 /Zc:preprocessor)
endif()
if(WIN32)
  add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set(GGML_BUILD_NUMBER 0)
set(GGML_BUILD_COMMIT "f85d6076")
add_subdirectory(third_party/whisper.cpp EXCLUDE_FROM_ALL)

add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE third_party)

add_library(recording_asr src/whisper_runner.cpp src/packet_recording.cpp src/recording_asr.cpp)
target_include_directories(recording_asr PUBLIC include)
target_link_libraries(recording_asr PUBLIC whisper OpenSSL::Crypto Threads::Threads nlohmann_json)

add_executable(voice_risk_asr src/asr_main.cpp src/logger.cpp)
target_link_libraries(voice_risk_asr PRIVATE recording_asr)

option(VOICE_RISK_ASR_ONLY "Build only the standalone recording ASR" OFF)
if(VOICE_RISK_ASR_ONLY)
  return()
endif()

find_package(CURL REQUIRED)

set(VOICE_RISK_MYSQL_TARGET "")
if(WIN32)
  find_package(unofficial-libmariadb CONFIG QUIET)
  if(TARGET unofficial::libmariadb)
    set(VOICE_RISK_MYSQL_TARGET unofficial::libmariadb)
  endif()
endif()
if(NOT VOICE_RISK_MYSQL_TARGET)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(MYSQLCLIENT REQUIRED IMPORTED_TARGET mysqlclient)
  set(VOICE_RISK_MYSQL_TARGET PkgConfig::MYSQLCLIENT)
endif()

add_library(mvp_core
  src/logger.cpp
  src/curl_global.cpp
  src/dashscope_client.cpp
  src/object_store.cpp
  src/store.cpp
  src/pipeline.cpp
  src/http.cpp)
target_include_directories(mvp_core PUBLIC include)
target_compile_definitions(mvp_core PRIVATE MVP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(mvp_core PUBLIC recording_asr ${VOICE_RISK_MYSQL_TARGET} CURL::libcurl
  OpenSSL::SSL OpenSSL::Crypto Threads::Threads nlohmann_json)
if(WIN32)
  target_link_libraries(mvp_core PUBLIC ws2_32 crypt32 bcrypt)
endif()

add_executable(voice_risk_mvp src/main.cpp)
target_link_libraries(voice_risk_mvp PRIVATE mvp_core)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_logger tests/test_logger.cpp)
  target_link_libraries(test_logger PRIVATE mvp_core)
  add_test(NAME logger COMMAND test_logger)

  add_executable(test_whisper_reuse tests/test_whisper_reuse.cpp src/whisper_runner.cpp src/logger.cpp)
  target_include_directories(test_whisper_reuse PRIVATE include
    third_party/whisper.cpp/include third_party/whisper.cpp/ggml/include)
  target_link_libraries(test_whisper_reuse PRIVATE Threads::Threads nlohmann_json)
  add_test(NAME whisper_reuse COMMAND test_whisper_reuse)

  add_executable(test_packet_recording tests/test_packet_recording.cpp)
  target_link_libraries(test_packet_recording PRIVATE mvp_core)
  add_test(NAME packet_recording COMMAND test_packet_recording)

  add_executable(test_mvp tests/test_mvp.cpp tests/test_io_safety.cpp)
  target_link_libraries(test_mvp PRIVATE mvp_core)
  add_test(NAME mvp_core_unit COMMAND test_mvp --core)
  add_test(NAME mvp_unit COMMAND test_mvp)
  add_test(NAME mvp_mysql COMMAND test_mvp --mysql)
  set_tests_properties(mvp_core_unit mvp_unit mvp_mysql PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME mvp_annotation COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_annotation.py")
  endif()
endif()

cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
project(speed_trainer)

# 1. LibTorch 경로 설정
# 압축을 푼 실제 경로로 확인해 주세요.
set(CMAKE_PREFIX_PATH "C:/libtorch")

# 2. LibTorch 패키지 불러오기
find_package(Torch REQUIRED)

# 3. C++ 표준 설정 (MSVC 호환을 위해 17 이상 권장)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 4. C ABI 공유 라이브러리
add_library(speed_trainer SHARED trainer.cpp driving.cpp)
set_target_properties(speed_trainer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
)

# 5. LibTorch 라이브러리 연결
target_link_libraries(speed_trainer PRIVATE "${TORCH_LIBRARIES}")

# 6. [중요] MSVC 전용: 빌드 후 LibTorch DLL을 공유 라이브러리 폴더로 복사
if (MSVC)
  target_compile_options(speed_trainer PRIVATE /utf-8)
  # LibTorch의 lib 폴더 내의 모든 .dll 파일을 찾아서 복사합니다.
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET speed_trainer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:speed_trainer>
    COMMENT "Copying LibTorch DLLs next to the trainer library..."
  )
endif()
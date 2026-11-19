cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
project(libtorch_test)

# 1. LibTorch 경로 설정
# 압축을 푼 실제 경로로 확인해 주세요.
set(CMAKE_PREFIX_PATH "C:/libtorch")

# 2. LibTorch 패키지 불러오기
find_package(Torch REQUIRED)

# 3. C++ 표준 설정 (MSVC 호환을 위해 17 이상 권장)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 4. 소스 파일 추가
add_executable(libtorch_test main.cpp Plotter.cpp)

# 5. LibTorch 라이브러리 연결
target_link_libraries(libtorch_test "${TORCH_LIBRARIES}")

# 6. [중요] MSVC 전용: 빌드 후 모든 DLL 파일을 실행 파일 폴더로 자동 복사
if (MSVC)
  # LibTorch의 lib 폴더 내의 모든 .dll 파일을 찾아서 복사합니다.
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET libtorch_test POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:libtorch_test>
    COMMENT "Copying LibTorch DLLs to the executable directory..."
  )
endif()
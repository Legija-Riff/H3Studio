cmake_minimum_required(VERSION 3.24)
project(H3StudioCuda LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.8 REQUIRED)

add_library(h3_cuda SHARED src/runtime.cu)
target_include_directories(h3_cuda PUBLIC include)
target_compile_features(h3_cuda PRIVATE cxx_std_17)
set_target_properties(h3_cuda PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75;80;86;89;90"
  CUDA_RUNTIME_LIBRARY Shared
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  OUTPUT_NAME "h3_cuda"
)

target_link_libraries(h3_cuda PRIVATE CUDA::cudart CUDA::cublas)
target_compile_definitions(h3_cuda PRIVATE H3_CUDA_BUILD=1 WIN32_LEAN_AND_MEAN NOMINMAX)

include(GNUInstallDirs)
install(TARGETS h3_cuda
  RUNTIME_DEPENDENCY_SET h3_cuda_runtime_deps
  RUNTIME DESTINATION .
  LIBRARY DESTINATION .
  ARCHIVE DESTINATION lib
)
install(RUNTIME_DEPENDENCY_SET h3_cuda_runtime_deps
  DIRECTORIES "${CUDAToolkit_BIN_DIR}"
  PRE_EXCLUDE_REGEXES "api-ms-win-.*" "ext-ms-win-.*"
  POST_EXCLUDE_REGEXES ".*[Ww]indows[/\\\\]System32[/\\\\].*" ".*[Ww]indows[/\\\\]SysWOW64[/\\\\].*"
  RUNTIME DESTINATION .
)

option(STRATA_RESTORE_MMQ "Restored llama.cpp MMQ prompt kernels (experimental port; OFF keeps mmq_absent.cpp)" OFF)

if(STRATA_RESTORE_MMQ AND STRATA_ENABLE_CUDA)
  message(WARNING "STRATA_RESTORE_MMQ is HIP-only in this wave")
endif()

function(strata_hip_mmq_restored)
  set(_mmq_gg "${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata-llama-mmq/ggml")
  set(_mmq_cuda "${_mmq_gg}/src/ggml-cuda")
  set(GGML_VERSION "pinned")
  set(GGML_BUILD_COMMIT "c77572806")
  configure_file("${_mmq_gg}/src/ggml-version.h.in" "${CMAKE_CURRENT_BINARY_DIR}/strata-mmq/ggml-version.h" @ONLY)
  add_library(strata_mmq_ggml_base STATIC "${_mmq_gg}/src/ggml.c" "${_mmq_gg}/src/ggml-quants.c"
              "${_mmq_gg}/src/ggml-backend.cpp" "${_mmq_gg}/src/ggml-threading.cpp"
              "${_mmq_gg}/src/ggml-alloc.c" "${_mmq_gg}/src/ggml-backend-meta.cpp")
  target_include_directories(strata_mmq_ggml_base PRIVATE "${_mmq_gg}/include" "${_mmq_gg}/src"
                             "${CMAKE_CURRENT_BINARY_DIR}/strata-mmq")
  set(_mmq_sources src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu
      "${_mmq_cuda}/mmq.cu" "${_mmq_cuda}/quantize.cu")
  foreach(_type q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 q4_k q5_k q5_1 q6_k)
    list(APPEND _mmq_sources "${_mmq_cuda}/template-instances/mmq-instance-${_type}.cu")
  endforeach()
  set_source_files_properties(${_mmq_sources} PROPERTIES LANGUAGE HIP)
  add_library(strata_mmq_restored STATIC ${_mmq_sources})
  target_include_directories(strata_mmq_restored PRIVATE "${_mmq_gg}/include" "${_mmq_gg}/src" "${_mmq_cuda}"
                             PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_definitions(strata_mmq_restored PRIVATE GGML_USE_HIP=1 STRATA_MMQ_KQUANTS=1)
  target_link_libraries(strata_mmq_restored PUBLIC strata_mmq_ggml_base hip::host roc::hipblas)
endfunction()

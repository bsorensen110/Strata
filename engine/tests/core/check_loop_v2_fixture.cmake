file(SHA256 "${FIXTURE}" actual)
if(NOT actual STREQUAL "835ae3990cb139a9b0fe40ea4a20fd9ea9bfe10ca31215719594f529f6c8c271")
  message(FATAL_ERROR "E3b fixture SHA256 mismatch: ${actual}")
endif()

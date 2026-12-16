file(SHA256 "${FIXTURE}" actual)
if(NOT actual STREQUAL "7915af2bcde0f84e378cf860fbb344b56635cffc8265467cfbe86cef8b285ace")
  message(FATAL_ERROR "vendored helper geometry oracle SHA-256 mismatch: ${actual}")
endif()

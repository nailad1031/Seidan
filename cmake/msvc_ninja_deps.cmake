# A configure-time environment change does not reach a later `ninja` process.
# Normalize diagnostics in the actual compile commands as well.  CMake's
# compiler launchers also cover ggml's C/C++ targets added below this directory.
if(CMAKE_HOST_WIN32 AND CMAKE_GENERATOR MATCHES "^Ninja" AND
   CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  foreach(_strata_lang IN ITEMS C CXX)
    if(NOT DEFINED CMAKE_${_strata_lang}_COMPILER_LAUNCHER)
      set(CMAKE_${_strata_lang}_COMPILER_LAUNCHER "$ENV{CMAKE_${_strata_lang}_COMPILER_LAUNCHER}")
    endif()
    set(_strata_launcher "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/msvc_showincludes.cmake" --)
    if(CMAKE_${_strata_lang}_COMPILER_LAUNCHER)
      list(APPEND _strata_launcher ${CMAKE_${_strata_lang}_COMPILER_LAUNCHER})
    endif()
    set(CMAKE_${_strata_lang}_COMPILER_LAUNCHER "${_strata_launcher}")
  endforeach()
  unset(_strata_lang)
  unset(_strata_launcher)

  # Existing compiler-detection files may still contain a localized prefix.
  # Enabling C for ggml can load one later, so set the Ninja parser prefix after
  # all subdirectories/languages have been processed.  Changing the launcher
  # also invalidates old compile commands on the next explicitly requested build.
  cmake_language(DEFER CALL set CMAKE_CL_SHOWINCLUDES_PREFIX "Note: including file: ")
endif()

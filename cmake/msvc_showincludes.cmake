# Some MSVC installations contain only Japanese resources, so VSLANG alone
# cannot select English. Preserve compiler output bytes except for the include
# prefix, which Ninja must see in the same encoding as rules.ninja (ASCII).
set(ENV{VSLANG} 1033)
set(_command)
math(EXPR _last "${CMAKE_ARGC} - 1")
foreach(_index RANGE 4 ${_last})
  # CMake lists cannot represent an element ending in a backslash. MSVC accepts
  # a forward slash at the end of directory options such as /Fd<directory>\.
  string(REGEX REPLACE "\\\\$" "/" _arg "${CMAKE_ARGV${_index}}")
  string(REPLACE ";" "\\;" _arg "${_arg}")
  list(APPEND _command "${_arg}")
endforeach()
execute_process(COMMAND ${_command}
  RESULT_VARIABLE _result OUTPUT_VARIABLE _out ERROR_VARIABLE _err
  ENCODING NONE)

# UTF-8 and CP932 are both used by the Japanese compiler on this host,
# depending on the console code page. No decoding of file paths is needed.
string(ASCII 131 129 131 130 58 32 131 67 131 147 131 78 131 139 129 91 131 104 32 131 116 131 64 131 67 131 139 58 _cp932_prefix)
foreach(_stream IN ITEMS _out _err)
  string(REPLACE "メモ: インクルード ファイル:" "Note: including file:" ${_stream} "${${_stream}}")
  string(REPLACE "${_cp932_prefix}" "Note: including file:" ${_stream} "${${_stream}}")
  if(NOT "${${_stream}}" STREQUAL "")
    message("${${_stream}}")
  endif()
endforeach()
if(NOT _result STREQUAL "0")
  message(FATAL_ERROR "MSVC compile failed: ${_result}")
endif()

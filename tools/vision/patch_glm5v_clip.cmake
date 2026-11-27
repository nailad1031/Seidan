# Patch tools/mtmd/clip.cpp in pinned llama.cpp (5c739a3cd770d333da3c3c21fd1e96f2881a6a66)
# to enable GLM5V's dynamic image-token budget limit (strictly idempotent, CRLF/LF safe).
if(NOT DEFINED CLIP_CPP OR NOT EXISTS "${CLIP_CPP}")
    message(FATAL_ERROR "CLIP_CPP not found: ${CLIP_CPP}")
endif()

file(READ "${CLIP_CPP}" content)

set(marker "// glm4v tower with clamped SwiGLU, ceil-aligned resize and its own token budget")
set(needle "get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);")
set(patch_line "hparams.set_limit_image_tokens();")

string(FIND "${content}" "${marker}" pos_start)
if(pos_start EQUAL -1)
    message(FATAL_ERROR "GLM5V hparams marker not found in ${CLIP_CPP}")
endif()

# Slice the entire GLM5V switch case from `marker` through its closing `break;`
string(SUBSTRING "${content}" ${pos_start} -1 tail_from_marker)
string(FIND "${tail_from_marker}" "break;" break_rel)
if(break_rel EQUAL -1)
    message(FATAL_ERROR "Closing 'break;' not found after GLM5V marker in ${CLIP_CPP}")
endif()
math(EXPR block_len "${break_rel} + 6")
string(SUBSTRING "${tail_from_marker}" 0 ${block_len} block)

string(FIND "${block}" "${patch_line}" already_patched)
if(NOT already_patched EQUAL -1)
    message(STATUS "seidan-vision: clip.cpp GLM5V token budget patch already applied")
    return()
endif()

string(FIND "${block}" "${needle}" rel_pos)
if(rel_pos EQUAL -1)
    message(FATAL_ERROR "Anchor '${needle}' not found in GLM5V hparams block of ${CLIP_CPP}")
endif()

string(LENGTH "${needle}" needle_len)
math(EXPR insert_pos "${pos_start} + ${rel_pos} + ${needle_len}")
string(SUBSTRING "${content}" 0 ${insert_pos} before_part)
string(SUBSTRING "${content}" ${insert_pos} -1 after_part)

file(WRITE "${CLIP_CPP}" "${before_part}\n                        ${patch_line}${after_part}")
message(STATUS "seidan-vision: applied GLM5V image-token-budget patch to ${CLIP_CPP}")

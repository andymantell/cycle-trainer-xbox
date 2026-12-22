# Packs every model (assets/models/*.glb) into one file for the Xbox
# package: OUT_DIR/models.pack (the .glb files one after another, in name
# order) and OUT_DIR/models.idx (a line "name size" each, the same order).
# One file read straight through loads far faster from the console's hard
# disk than 547 little ones (core/meshes.cpp, readPack).
#
#   cmake -DMODELS_DIR=<game/assets/models> -DOUT_DIR=<dir> -P pack_models.cmake
file(GLOB names RELATIVE ${MODELS_DIR} ${MODELS_DIR}/*.glb)
list(SORT names)
file(MAKE_DIRECTORY ${OUT_DIR})
set(index "")
foreach(n ${names})
  file(SIZE ${MODELS_DIR}/${n} size)
  string(REGEX REPLACE "\\.glb$" "" stem ${n})
  string(APPEND index "${stem} ${size}\n")
endforeach()
# (Names relative to the folder, to keep the command line short on Windows;
# and in batches, since all the names together pass Windows' 32767
# character limit on a command line: each batch to a part, then the parts
# joined in order.)
set(parts "")
set(batch "")
set(chars 0)
set(nparts 0)
foreach(n ${names} "")
  string(LENGTH "${n}" len)
  if (batch AND (n STREQUAL "" OR chars GREATER 12000))
    set(part ${OUT_DIR}/models.part${nparts})
    execute_process(COMMAND ${CMAKE_COMMAND} -E cat ${batch} WORKING_DIRECTORY ${MODELS_DIR}
                    OUTPUT_FILE ${part} RESULT_VARIABLE failed)
    if (failed)
      message(FATAL_ERROR "packing the models failed")
    endif()
    list(APPEND parts models.part${nparts})
    math(EXPR nparts "${nparts} + 1")
    set(batch "")
    set(chars 0)
  endif()
  if (NOT n STREQUAL "")
    list(APPEND batch ${n})
    math(EXPR chars "${chars} + ${len} + 1")
  endif()
endforeach()
execute_process(COMMAND ${CMAKE_COMMAND} -E cat ${parts} WORKING_DIRECTORY ${OUT_DIR}
                OUTPUT_FILE ${OUT_DIR}/models.pack.tmp RESULT_VARIABLE failed)
if (failed)
  message(FATAL_ERROR "packing the models failed")
endif()
foreach(p ${parts})
  file(REMOVE ${OUT_DIR}/${p})
endforeach()
file(SIZE ${OUT_DIR}/models.pack.tmp packed)
file(RENAME ${OUT_DIR}/models.pack.tmp ${OUT_DIR}/models.pack)
file(WRITE ${OUT_DIR}/models.idx "${index}")
list(LENGTH names count)
message(STATUS "Packed ${count} models, ${packed} bytes")

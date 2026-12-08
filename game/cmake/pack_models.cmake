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
# (Names relative to the folder, to keep the command line short on Windows.)
execute_process(COMMAND ${CMAKE_COMMAND} -E cat ${names} WORKING_DIRECTORY ${MODELS_DIR}
                OUTPUT_FILE ${OUT_DIR}/models.pack.tmp RESULT_VARIABLE failed)
if (failed)
  message(FATAL_ERROR "packing the models failed")
endif()
file(SIZE ${OUT_DIR}/models.pack.tmp packed)
file(RENAME ${OUT_DIR}/models.pack.tmp ${OUT_DIR}/models.pack)
file(WRITE ${OUT_DIR}/models.idx "${index}")
list(LENGTH names count)
message(STATUS "Packed ${count} models, ${packed} bytes")

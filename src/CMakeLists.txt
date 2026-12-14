cmake_minimum_required(VERSION 3.16)
project(snipocr LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED OpenVINO_DIR AND DEFINED ENV{OpenVINO_DIR})
  set(OpenVINO_DIR $ENV{OpenVINO_DIR})
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)

# Models live in the git-ignored models/ tree (see DEVELOPMENT.md). Every default below can be
# overridden with -D<var>=<path>.
set(SNIPOCR_MODELS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../models" CACHE PATH "repo models/ tree")
set(SNIPOCR_IR_DIR "${SNIPOCR_MODELS_ROOT}/formula-rec/plus-M-ov"
    CACHE PATH "plus-M FP16 IR (backbone, cross_kv, head_step: .xml + .bin; optional head_kv = fallback head)")
set(SNIPOCR_IR_INT8_DIR "${SNIPOCR_MODELS_ROOT}/formula-rec/plus-M-ov-int8"
    CACHE PATH "optional plus-M INT8 IR (head_step/head_kv weight-only, backbone full INT8)")
set(SNIPOCR_MFD_ONNX "${SNIPOCR_MODELS_ROOT}/formula-det/mfd-yolo26s-v9e/mfd.onnx"
    CACHE FILEPATH "yolo26s formula detector ONNX (mfd.onnx)")
set(SNIPOCR_DET_ONNX "${SNIPOCR_MODELS_ROOT}/text-det/PP-OCRv6_small_det/inference.onnx"
    CACHE FILEPATH "PP-OCRv6-small det ONNX")
set(SNIPOCR_REC_ONNX "${SNIPOCR_MODELS_ROOT}/text-rec/PP-OCRv6_small_rec/inference.onnx"
    CACHE FILEPATH "PP-OCRv6-small rec ONNX")

# Required inputs: fail configure with a clear message instead of building an
# exe that dies at start-up. Only the plus-M IR files stay optional.
# Text assets live beside the models they belong to (src/tools/make_assets.py writes them from
# the downloaded inference.yml files). Empty = default next to the rec ONNX / the plus-M IR.
set(SNIPOCR_KEYS_FILE "" CACHE FILEPATH "PP-OCRv6 rec dictionary (default: ppocr_keys.txt beside SNIPOCR_REC_ONNX)")
set(SNIPOCR_VOCAB_FILE "" CACHE FILEPATH "plus-M token table (default: vocab.tsv in SNIPOCR_IR_DIR; model.json is taken from the same directory)")
get_filename_component(_rec_dir "${SNIPOCR_REC_ONNX}" DIRECTORY)
set(_keys_file "${SNIPOCR_KEYS_FILE}")
if(_keys_file STREQUAL "")
  set(_keys_file "${_rec_dir}/ppocr_keys.txt")
endif()
set(_vocab_file "${SNIPOCR_VOCAB_FILE}")
if(_vocab_file STREQUAL "")
  set(_vocab_file "${SNIPOCR_IR_DIR}/vocab.tsv")
endif()
# model.json (formula model config, src/tools/make_assets.py) sits beside vocab.tsv.
get_filename_component(_vocab_dir "${_vocab_file}" DIRECTORY)
set(_model_json "${_vocab_dir}/model.json")
foreach(_pair
    "SNIPOCR_MFD_ONNX|formula detector (mfd.onnx)"
    "SNIPOCR_DET_ONNX|PP-OCRv6-small det"
    "SNIPOCR_REC_ONNX|PP-OCRv6-small rec"
    "_keys_file|ppocr_keys.txt (python3 -I src/tools/make_assets.py, or -DSNIPOCR_KEYS_FILE)")
  string(REPLACE "|" ";" _pair "${_pair}")
  list(GET _pair 0 _var)
  list(GET _pair 1 _what)
  if(NOT EXISTS "${${_var}}")
    message(FATAL_ERROR
      "snipocr: required file for ${_what} not found: '${${_var}}'. "
      "Set -D${_var}=<path> to an existing file (for _keys_file: SNIPOCR_KEYS_FILE).")
  endif()
endforeach()

# Tuning files (our own policy values, one per component; see "Configuration" in DEVELOPMENT.md),
# copied next to the models. The exe uses built-in defaults with a warning when one is missing.
set(SNIPOCR_CONFIG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/config" CACHE PATH
    "folder with formula.tuning.json, mfd.tuning.json, det.tuning.json, rec.tuning.json, pipeline.tuning.json")
foreach(_f formula mfd det rec pipeline)
  if(NOT EXISTS "${SNIPOCR_CONFIG_DIR}/${_f}.tuning.json")
    message(FATAL_ERROR
      "snipocr: tuning file not found: '${SNIPOCR_CONFIG_DIR}/${_f}.tuning.json'. "
      "Set -DSNIPOCR_CONFIG_DIR=<folder> to a folder that has the five *.tuning.json files (default: src/config).")
  endif()
endforeach()

set(SNIPOCR_CORE_SOURCES
  core/util.cpp
  core/flat_json.cpp
  core/tuning.cpp
  core/args.cpp
  core/image.cpp
  core/formula_pre.cpp
  core/latex.cpp
  core/model_config.cpp
  core/formula_decode.cpp
  core/detect.cpp
  core/tiling.cpp
  core/text_rec.cpp
  core/formula_rec.cpp
  core/pipeline.cpp
  core/output.cpp
  core/devtools.cpp
  core/live_handoff.cpp)
add_executable(snipocr snipocr.cpp ${SNIPOCR_CORE_SOURCES})
target_include_directories(snipocr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_link_libraries(snipocr PRIVATE openvino::runtime)

# Live Text overlay host: plain Win32 + GDI, no OpenVINO. snipocr.exe starts it
# from its own directory when a Snipaste pin asked for the OCR.
if(WIN32)
  add_executable(snipocr-live WIN32 live/snipocr-live.cpp live/live_model.cpp)
  target_compile_definitions(snipocr-live PRIVATE UNICODE _UNICODE)
  add_dependencies(snipocr snipocr-live)
endif()
# Selection model test (platform-neutral part of the overlay): `live_model_test [dir]`.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/live_model_test.cpp")
  add_executable(live_model_test EXCLUDE_FROM_ALL tests/live_model_test.cpp live/live_model.cpp)
endif()

# Pip-wheel OpenVINO keeps .so files in site-packages/openvino/libs. Embed that
# directory so src/build/snipocr runs without extra LD_LIBRARY_PATH.
if(UNIX AND NOT APPLE)
  get_target_property(_ov_loc openvino::runtime IMPORTED_LOCATION_RELEASE)
  if(NOT _ov_loc)
    get_target_property(_ov_loc openvino::runtime IMPORTED_LOCATION)
  endif()
  if(_ov_loc)
    get_filename_component(_ov_libdir "${_ov_loc}" DIRECTORY)
    set_target_properties(snipocr PROPERTIES
      BUILD_RPATH "${_ov_libdir}"
      INSTALL_RPATH "${_ov_libdir}")
  endif()
endif()

# Assets are copied by an always-run target, so an edited asset reaches the
# build dir even when snipocr itself does not relink.
add_custom_target(snipocr_assets ALL DEPENDS snipocr)

function(snipocr_copy_optional src dest_name)
  if(EXISTS "${src}")
    get_filename_component(_dest_sub "${dest_name}" DIRECTORY)
    add_custom_command(TARGET snipocr_assets POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:snipocr>/${_dest_sub}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${src}" "$<TARGET_FILE_DIR:snipocr>/${dest_name}"
      VERBATIM)
  else()
    message(STATUS "snipocr: optional file missing, not copied: ${src}")
  endif()
endfunction()

if(WIN32)
  # Only what the CPU + ONNX + IR path loads (instead of the whole OpenVINO
  # directory): no GPU/NPU/auto/hetero/batch plugins, no TF/Paddle/PyTorch/... frontends.
  # A missing file fails the build (copy_if_different). tbbbind_2_5.dll (NUMA pinning) is
  # not needed on a desktop and is not copied.
  set(SNIPOCR_OV_DLLS
      openvino.dll
      openvino_intel_cpu_plugin.dll
      openvino_onnx_frontend.dll
      openvino_ir_frontend.dll
      tbb12.dll
      tbbmalloc.dll)
  foreach(_dll ${SNIPOCR_OV_DLLS})
    add_custom_command(TARGET snipocr POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "$<TARGET_FILE_DIR:openvino::runtime>/${_dll}"
              "$<TARGET_FILE_DIR:snipocr>/${_dll}"
      VERBATIM)
  endforeach()
  # Fallback if a future OpenVINO needs another DLL: copy the whole directory instead.
  # add_custom_command(TARGET snipocr POST_BUILD
  #   COMMAND ${CMAKE_COMMAND} -E copy_directory
  #           "$<TARGET_FILE_DIR:openvino::runtime>" "$<TARGET_FILE_DIR:snipocr>"
  #   COMMENT "Copy all OpenVINO DLLs next to snipocr.exe")
endif()

# Layout next to the exe (the exe resolves these relative to its own directory):
#   models/mfd.onnx   models/ppocr/{det,rec}.onnx + ppocr_keys.txt
#   models/ppocr/{det,rec}.json: text model settings from inference.yml (make_assets.py)
#   tuning files (src/config/): models/mfd.tuning.json, models/ppocr/{det,rec}.tuning.json,
#   models/plus-M/tuning.json, models/pipeline.tuning.json
#   models/plus-M/{backbone,cross_kv,head_step}.{xml,bin} + vocab.tsv + model.json   cache/ov/ (runtime)
#   (optional head_kv.{xml,bin}: legacy head, used automatically only when cross_kv/head_step are missing)
# Everything is copied from the git-ignored models/ tree (see the SNIPOCR_* variables above);
# vocab.tsv, model.json and ppocr_keys.txt are made there by src/tools/make_assets.py.
snipocr_copy_optional("${_vocab_file}" "models/plus-M/vocab.tsv")
snipocr_copy_optional("${_model_json}" "models/plus-M/model.json")  # optional; without it the exe logs a warning and uses built-in defaults (the INT8 files use it too)
snipocr_copy_optional("${_keys_file}" "models/ppocr/ppocr_keys.txt")
# plus-M FP16 (optional: --det-only and --text work without it).
foreach(f backbone.xml backbone.bin cross_kv.xml cross_kv.bin head_step.xml head_step.bin)
  snipocr_copy_optional("${SNIPOCR_IR_DIR}/${f}" "models/plus-M/${f}")
endforeach()
# head_kv is only the fallback head (slower, used when cross_kv/head_step are missing); the release
# packages do not ship it.
foreach(f head_kv.xml head_kv.bin)
  snipocr_copy_optional("${SNIPOCR_IR_DIR}/${f}" "models/plus-M/${f}")
endforeach()
# Optional INT8 plus-M (SNIPOCR_PLUSM_INT8=1 / --fast at run time): whatever of
# backbone/cross_kv/head_step (and the fallback head_kv) .xml/.bin exists in
# SNIPOCR_IR_INT8_DIR goes to models/plus-M-int8/. Absent = not copied.
if(IS_DIRECTORY "${SNIPOCR_IR_INT8_DIR}")
  foreach(f backbone.xml backbone.bin cross_kv.xml cross_kv.bin head_step.xml head_step.bin head_kv.xml head_kv.bin)
    if(EXISTS "${SNIPOCR_IR_INT8_DIR}/${f}")
      snipocr_copy_optional("${SNIPOCR_IR_INT8_DIR}/${f}" "models/plus-M-int8/${f}")
    endif()
  endforeach()
endif()
snipocr_copy_optional("${SNIPOCR_MFD_ONNX}" "models/mfd.onnx")
snipocr_copy_optional("${SNIPOCR_DET_ONNX}" "models/ppocr/det.onnx")
snipocr_copy_optional("${SNIPOCR_REC_ONNX}" "models/ppocr/rec.onnx")
# Text model settings (src/tools/make_assets.py: model.json beside each ONNX). Optional; without
# them the exe logs a warning and uses built-in defaults.
get_filename_component(_det_dir "${SNIPOCR_DET_ONNX}" DIRECTORY)
if(EXISTS "${_det_dir}/model.json")
  snipocr_copy_optional("${_det_dir}/model.json" "models/ppocr/det.json")
endif()
if(EXISTS "${_rec_dir}/model.json")
  snipocr_copy_optional("${_rec_dir}/model.json" "models/ppocr/rec.json")
endif()

# Tuning files from SNIPOCR_CONFIG_DIR (checked above), beside the models they tune.
snipocr_copy_optional("${SNIPOCR_CONFIG_DIR}/formula.tuning.json" "models/plus-M/tuning.json")
snipocr_copy_optional("${SNIPOCR_CONFIG_DIR}/mfd.tuning.json" "models/mfd.tuning.json")
snipocr_copy_optional("${SNIPOCR_CONFIG_DIR}/det.tuning.json" "models/ppocr/det.tuning.json")
snipocr_copy_optional("${SNIPOCR_CONFIG_DIR}/rec.tuning.json" "models/ppocr/rec.tuning.json")
snipocr_copy_optional("${SNIPOCR_CONFIG_DIR}/pipeline.tuning.json" "models/pipeline.tuning.json")

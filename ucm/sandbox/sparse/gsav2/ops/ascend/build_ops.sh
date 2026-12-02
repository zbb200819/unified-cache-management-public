#!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
# Modified from 
# https://github.com/vllm-project/vllm-ascend/blob/main/csrc/build.sh

set -e

CURRENT_DIR=$(dirname $(readlink -f ${BASH_SOURCE[0]}))
BUILD_DIR=${CURRENT_DIR}/build
OUTPUT_DIR=${CURRENT_DIR}/output
USER_ID=$(id -u)
PARENT_JOB="false"
CHECK_COMPATIBLE="true"
ASAN="false"
COV="false"
VERBOSE="false"
COMMON_DST="${CURRENT_DIR}/attention/common/op_kernel"
COMMON_STAGED="false"
CANN_COMMON=""

if [ "${USER_ID}" != "0" ]; then
    DEFAULT_TOOLKIT_INSTALL_DIR="${HOME}/Ascend/ascend-toolkit/latest"
    DEFAULT_INSTALL_DIR="${HOME}/Ascend/latest"
else
    DEFAULT_TOOLKIT_INSTALL_DIR="/usr/local/Ascend/ascend-toolkit/latest"
    DEFAULT_INSTALL_DIR="/usr/local/Ascend/latest"
fi

CUSTOM_OPTION="-DBUILD_OPEN_PROJECT=ON"

function help_info() {
    echo "Usage: $0 [options]"
    echo "Options:"
    echo
    echo "-h|--help            Displays help message."
    echo
    echo "-n|--op-name         Specifies the compiled operator. If there are multiple values, separate them with semicolons and use quotation marks. The default is all."
    echo "                     For example: -n \"flash_attention_score\" or -n \"flash_attention_score;flash_attention_score_grad\""
    echo
    echo "-c|--compute-unit    Specifies the chip type. If there are multiple values, separate them with semicolons and use quotation marks. The default is ascend910b."
    echo "                     For example: -c \"ascend910b\" or -c \"ascend910b;ascend310p\""
    echo
    echo "--cov                Compiles with cov."
    echo
    echo "--verbose            Displays more compilation information."
    echo
}

function log() {
    local current_time=`date +"%Y-%m-%d %H:%M:%S"`
    echo "[$current_time] "$1
}

function cleanup_common_deps()
{
    if [ "${COMMON_STAGED}" == "true" ]; then
        rm -rf "${COMMON_DST}"
    fi
}

function prepare_common_deps()
{
    if [ -e "${COMMON_DST}" ]; then
        log "ERROR: ${COMMON_DST} must be generated from CANN, not stored in the source tree. Remove it before building."
        exit 1
    fi

    if [ -n "${OPS_TRANSFORMER_COMMON_DIR:-}" ]; then
        CANN_COMMON="${OPS_TRANSFORMER_COMMON_DIR}"
    else
        for base in "${ASCEND_CANN_PACKAGE_PATH}" \
                    "${ASCEND_HOME_PATH:-}" \
                    "/usr/local/Ascend/ascend-toolkit/latest" \
                    "/usr/local/Ascend/cann-9.1.0" \
                    "/usr/local/Ascend/cann-9.2.1"; do
            candidate="${base}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common"
            if [ -n "${base}" ] && { [ -f "${candidate}/buffer.h" ] || [ -f "${candidate}/atvoss/util/buffer.h" ]; }; then
                CANN_COMMON="${candidate}"
                break
            fi
        done
    fi

    if [ -z "${CANN_COMMON}" ] || [ ! -d "${CANN_COMMON}" ]; then
        log "ERROR: CANN ops_transformer common headers not found. Set OPS_TRANSFORMER_COMMON_DIR to the container source directory."
        exit 1
    fi

    local common_files=(
        buffer.h
        buffer_manager.h
        buffers_policy.h
        buffer_mix_core.h
        CopyInL1.h
        FixpipeOut.h
        matmul.h
        offset_calculator.h
    )
    local required_files=("${common_files[@]}" "memcopy")

    declare -A scatter_map=(
        ["buffer.h"]="atvoss/util"
        ["buffer_manager.h"]="blaze/gemm/utils"
        ["buffers_policy.h"]="op_kernel"
        ["buffer_mix_core.h"]="op_kernel"
        ["CopyInL1.h"]="op_kernel"
        ["FixpipeOut.h"]="op_kernel"
        ["matmul.h"]="op_kernel"
        ["offset_calculator.h"]="op_kernel"
        ["memcopy"]="op_kernel"
        ["arch35/vf"]="op_kernel"
    )
    if [[ "${ascend_compute_unit}" == *"ascend950"* ]]; then
        required_files+=("arch35/vf")
    fi
    for file in "${required_files[@]}"; do
        local subdir="${scatter_map[$file]:-}"
        local found_path=""
        if [ -e "${CANN_COMMON}/${file}" ]; then
            found_path="${CANN_COMMON}/${file}"
        elif [ -n "${subdir}" ] && [ -e "${CANN_COMMON}/${subdir}/${file}" ]; then
            found_path="${CANN_COMMON}/${subdir}/${file}"
        fi
        if [ -z "${found_path}" ]; then
            log "ERROR: Missing ${CANN_COMMON}/${file} (also checked ${CANN_COMMON}/${subdir}/${file})"
            exit 1
        fi
    done

    log "Info: copying ops_transformer common headers from ${CANN_COMMON}"
    mkdir -p "${COMMON_DST}"
    COMMON_STAGED="true"
    if [[ "${ascend_compute_unit}" == *"ascend950"* ]]; then
        # A5 的 QSFA/Lightning 依赖还会递归引用 attn_buffer、arch_info 等头文件。
        cp -rf "${CANN_COMMON}/." "${COMMON_DST}/"

        if [ -d "${CANN_COMMON}/op_kernel" ]; then
            cp -rf "${CANN_COMMON}/op_kernel/." "${COMMON_DST}/"
        fi 

        if [ ! -f "${CANN_COMMON}/attn_buffer.h" ] && [ -d "${CURRENT_DIR}/common_extra" ]; then
            cp -rf "${CURRENT_DIR}/common_extra/." "${COMMON_DST}/"
        fi

        VF_HEADER="${COMMON_DST}/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
        if [ -f "${VF_HEADER}" ] && grep -q "vselrIndexesBuf" "${VF_HEADER}"; then
            echo '#define QSFA_CANN_HAS_VSELR 1' > "${COMMON_DST}/qsfa_cann_compat.h"
        else
            echo '#define QSFA_CANN_HAS_VSELR 0' > "${COMMON_DST}/qsfa_cann_compat.h"
        fi
    else
        for file in "${common_files[@]}"; do
            local subdir="${scatter_map[$file]:-}"
            if [ -f "${CANN_COMMON}/${file}" ]; then
                cp -f "${CANN_COMMON}/${file}" "${COMMON_DST}/"
            elif [ -n "${subdir}" ] && [ -f "${CANN_COMMON}/${subdir}/${file}" ]; then
                cp -f "${CANN_COMMON}/${subdir}/${file}" "${COMMON_DST}/"
            else
                log "ERROR: Cannot find ${file} to copy"
                exit 1
            fi
        done
        if [ -d "${CANN_COMMON}/memcopy" ]; then
            cp -rf "${CANN_COMMON}/memcopy" "${COMMON_DST}/"
        elif [ -d "${CANN_COMMON}/op_kernel/memcopy" ]; then
            cp -rf "${CANN_COMMON}/op_kernel/memcopy" "${COMMON_DST}/"
        else
            log "ERROR: Cannot find memcopy dir"
            exit 1
        fi
    fi
}

trap cleanup_common_deps EXIT

function set_env()
{
    source $ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash || echo "0"

    export BISHENG_REAL_PATH=$(which bisheng || true)

    if [ -z "${BISHENG_REAL_PATH}" ];then
        log "Error: bisheng compilation tool not found, Please check whether the cann package or environment variables are set."
        exit 1
    fi
}

function clean()
{
    if [ -n "${BUILD_DIR}" ];then
        rm -rf ${BUILD_DIR}
    fi
    mkdir -p ${BUILD_DIR} ${OUTPUT_DIR}
}

function cmake_config()
{
    local extra_option="$1"
    log "Info: cmake config ${CUSTOM_OPTION} ${extra_option} ."
    cmake ..  ${CUSTOM_OPTION} ${extra_option}
}

function build()
{
    local target="$1"
    if [ "${VERBOSE}" == "true" ];then
        local option="--verbose"
    fi
    cmake --build . --target ${target} ${JOB_NUM} ${option}
}

function gen_bisheng(){
    local ccache_program=$1
    local gen_bisheng_dir=${BUILD_DIR}/gen_bisheng_dir

    if [ ! -d "${gen_bisheng_dir}" ];then
        mkdir -p ${gen_bisheng_dir}
    fi

    pushd ${gen_bisheng_dir}
    $(> bisheng)
    echo "#!/bin/bash" >> bisheng
    echo "ccache_args=""\"""${ccache_program} ${BISHENG_REAL_PATH}""\"" >> bisheng
    echo "args=""$""@" >> bisheng

    if [ "${VERBOSE}" == "true" ];then
        echo "echo ""\"""$""{ccache_args} ""$""args""\"" >> bisheng
    fi

    echo "eval ""\"""$""{ccache_args} ""$""args""\"" >> bisheng
    chmod +x bisheng

    export PATH=${gen_bisheng_dir}:$PATH
    popd
}

function build_package(){
    build package
}

# GSA: CPack 生成的 .run 在 build/ 下，复制到 output/ 供 install.sh 使用
function collect_output(){
    local run_file=$(find ${BUILD_DIR} -maxdepth 1 -name "GSA-custom_ops*.run" | head -1)
    if [ -n "${run_file}" ]; then
        cp -f "${run_file}" ${OUTPUT_DIR}/
        log "Info: collected $(basename ${run_file}) -> ${OUTPUT_DIR}/"
    else
        log "ERROR: GSA-custom_ops*.run not found in ${BUILD_DIR}"
        exit 1
    fi
}

function build_host(){
    build_package
}

function build_kernel(){
    build ops_kernel
}

while [[ $# -gt 0 ]]; do
    case $1 in
    -h|--help)
        help_info
        exit
        ;;
    -n|--op-name)
        ascend_op_name="$2"
        shift 2
        ;;
    -c|--compute-unit)
        ascend_compute_unit="$2"
        shift 2
        ;;
    *)
        help_info
        exit 1
        ;;
    esac
done

if [ -n "${ascend_compute_unit}" ];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCEND_COMPUTE_UNIT=${ascend_compute_unit}"
fi

if [ -n "${ascend_op_name}" ];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCEND_OP_NAME=${ascend_op_name}"
fi

# GSA: 显式设置 vendor 名为 gsa，与 install.sh 的 vendors/gsa 路径一致
CUSTOM_OPTION="${CUSTOM_OPTION} -DVENDOR_NAME=gsa"

if [ -n "${ASCEND_HOME_PATH}" ];then
    ASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
elif [ -n "${ASCEND_OPP_PATH}" ];then
    ASCEND_CANN_PACKAGE_PATH=$(dirname ${ASCEND_OPP_PATH})
elif [ -d "${DEFAULT_TOOLKIT_INSTALL_DIR}" ];then
    ASCEND_CANN_PACKAGE_PATH=${DEFAULT_TOOLKIT_INSTALL_DIR}
elif [ -d "${DEFAULT_INSTALL_DIR}" ];then
    ASCEND_CANN_PACKAGE_PATH=${DEFAULT_INSTALL_DIR}
else
    log "Error: Please set the toolkit package installation directory through parameter -p|--package-path."
    exit 1
fi

if [ "${PARENT_JOB}" == "false" ];then
    CPU_NUM=$(($(cat /proc/cpuinfo | grep "^processor" | wc -l)*2))
    JOB_NUM="-j${CPU_NUM}"
fi

CUSTOM_OPTION="${CUSTOM_OPTION} -DCUSTOM_ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} -DCHECK_COMPATIBLE=${CHECK_COMPATIBLE}"

prepare_common_deps
set_env
clean

ccache_system=$(which ccache || true)
if [ -n "${ccache_system}" ];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DENABLE_CCACHE=ON -DCUSTOM_CCACHE=${ccache_system}"
    gen_bisheng ${ccache_system}
fi

cd ${BUILD_DIR}
cmake_config
build generate_compile_cmd
cmake_config
build_package
collect_output

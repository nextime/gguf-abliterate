#!/bin/bash
# build-docker.sh LLAMA_SRC BUILD_DIR [cuda|cpu]
# Builds abl-lab in a CUDA devel container (static, sm_86 by default; CUDA_ARCH to change it).
# Optional env: CCACHE_HOST_DIR (shared ccache), CPUS, J, MEM.
set -e
SRC=$(readlink -f "$1"); B=$(readlink -f "$2"); KIND=${3:-cuda}
LAB=$(dirname "$(readlink -f "$0")")
[ -f "$SRC/CMakeLists.txt" ] || { echo "no llama.cpp tree at $SRC"; exit 1; }
mkdir -p "$B"
CC_DIR=${CCACHE_HOST_DIR:-$B/.ccache}; mkdir -p "$CC_DIR"
if [ "$KIND" = cuda ]; then
  FLAGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-86} -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"
else
  FLAGS="-DGGML_CUDA=OFF"
fi
docker run --rm --name "abl-build-$(basename "$B")" --cpus "${CPUS:-6}" --cpu-shares 256 --memory "${MEM:-32g}" \
  --user 0 -e CCACHE_DIR=/ccache -e FLAGS="$FLAGS" -e J="${J:-6}" \
  -v "$SRC":/src:ro -v "$LAB":/lab:ro -v "$B":/build -v "$CC_DIR":/ccache \
  --entrypoint bash nvidia/cuda:12.6.3-devel-ubuntu24.04 -c '
apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq cmake git ccache ninja-build >/dev/null 2>&1
ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1; t0=$(date +%s)
cmake -S /lab -B /build -G Ninja -DLLAMA_SRC=/src -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache $FLAGS > /build/cmake.log 2>&1 || { tail -30 /build/cmake.log; exit 1; }
export LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LD_LIBRARY_PATH
cmake --build /build -j $J --target abl-lab > /build/build.log 2>&1; rc=$?
[ $rc -ne 0 ] && grep -E -A3 "error:|Killed|FAILED|undefined" /build/build.log | tail -40
chown -R '"$(id -u):$(id -g)"' /build /ccache
echo BUILD_RC=$rc secs=$(( $(date +%s)-t0 ))'

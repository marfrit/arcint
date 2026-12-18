#!/bin/bash
# Build arcint_<ver>_amd64.deb — LLM inference engine for Intel Arc.
#
# MUST run on Debian trixie amd64. arcint is a C++20 binary; building it on the
# Arch runner and installing it on trixie is the same cross-distro ABI skew that
# already forced the debian-aarch64 runner to exist (see the va-driver job's
# comment in the CI workflow). There is no debian-amd64 runner yet —
# until there is, this recipe is run on a trixie amd64 host by hand.
#
# Build dependencies: opencl-headers, ocl-icd-opencl-dev, git (applies
# contrib/llama.cpp/patches), python3 (embeds the OpenCL kernels), cmake, g++.
# Until 0.7.12 the package also linked the OpenVINO engine against an
# installed marfrit-openvino; that engine was retired in 0.8.0
# (docs/history.md), and older tags are built with the recipe at their tag.
set -euo pipefail

PKGVER=1.9.6
UPSTREAM_TAG=v${PKGVER}
PKGREL=1
# The public repository, not the fleet one. The fleet repo (still named
# "ligence", arcint's working title before the ligence.io collision) is private
# and carries operator-local notes; the published tree is the same code without
# them, so the package is built from what anyone can check.
SRC_URL="https://github.com/marfrit/arcint/archive/refs/tags/${UPSTREAM_TAG}.tar.gz"
# sha256 of https://github.com/marfrit/arcint/archive/refs/tags/v1.9.5.tar.gz,
# taken after the tag was pushed (recorded in the follow-up commit, as for every tag).
# 1.9.6's tarball does not exist before the tag, so this is still v1.9.5's sha: the
# commit after the tag puts 1.9.5's in place of it, as it did for 1.9.4.
ARCINT_TARBALL_SHA256=${ARCINT_TARBALL_SHA256:-85849b487125e51dd56250a979b1b45a6d43f6162f9f23ebc30ed4aeaf49f2ce}
# The libllama engine (--engine llama) builds against llama.cpp at this pin
# with contrib/llama.cpp/patches applied (contrib/llama.cpp/README.md): the
# GitHub tarball of the commit, checked by sha256.
LLAMA_COMMIT=74e7f44650e264c311e777cd894e24f9847dc050
LLAMA_URL="https://github.com/ggml-org/llama.cpp/archive/${LLAMA_COMMIT}.tar.gz"
LLAMA_TARBALL_SHA256=f87b6d9bc75ff26a60f706751634f5409c9aea9551499b9421fb1585bb611898
# 0.7.12 and older link the OpenVINO engine and depend on marfrit-openvino:
# building one of them here would re-issue a released version without that
# Depends. Refused; their recipe is the one at their tag.
case "$PKGVER" in 0.[0-7].*) echo "$PKGVER links OpenVINO: build it with the recipe at its tag" >&2; exit 1 ;; esac
HERE=$(dirname "$(readlink -f "$0")")

export SOURCE_DATE_EPOCH=1787990400

# Fail in a second, not after the downloads: the tools and the engine's
# build dependencies.
for t in curl git python3 cmake objdump strings; do
    command -v "$t" >/dev/null || { echo "$t is missing (build dependency)" >&2; exit 1; }
done
[ -f /usr/include/CL/cl.h ] || { echo "opencl-headers are missing (/usr/include/CL/cl.h)" >&2; exit 1; }
[ -n "${ARCINT_GIT_SHA:-}" ] || { echo "ARCINT_GIT_SHA is not set — /props would report 'unknown'" >&2; exit 1; }

work=$(mktemp -d)
trap "rm -rf $work" EXIT
cd "$work"

# ARCINT_SRC_TARBALL stays as an override for building an unpublished tree; the
# normal path is the anonymous URL above.
if [ -n "${ARCINT_SRC_TARBALL:-}" ]; then
    cp "$ARCINT_SRC_TARBALL" arcint.tar.gz
else
    curl --connect-timeout 10 --max-time 600 --retry 3 --retry-delay 5 \
         -sSLfo arcint.tar.gz "$SRC_URL"
fi
if [ -n "$ARCINT_TARBALL_SHA256" ]; then
    echo "$ARCINT_TARBALL_SHA256  arcint.tar.gz" | sha256sum -c
else
    echo "WARNING: no checksum set (ARCINT_TARBALL_SHA256) — $(sha256sum arcint.tar.gz | cut -d' ' -f1)"
fi
tar xzf arcint.tar.gz
SRC=$(find . -maxdepth 1 -mindepth 1 -type d | head -1)
[ -f "$SRC/CMakeLists.txt" ] || { echo "unexpected tarball layout: no CMakeLists.txt" >&2; exit 1; }

# The engine: llama.cpp at the pin, the patches from the arcint tarball itself,
# so the package and its source agree on them by construction.
mkdir llama && cd llama
# LLAMA_SRC_TARBALL: the same tarball from a local path, for a build host without
# internet access; the checksum below is checked either way.
if [ -n "${LLAMA_SRC_TARBALL:-}" ]; then
    cp "$LLAMA_SRC_TARBALL" llama.tar.gz
else
    curl --connect-timeout 10 --max-time 600 --retry 3 --retry-delay 5 -sSLfo llama.tar.gz "$LLAMA_URL"
fi
echo "$LLAMA_TARBALL_SHA256  llama.tar.gz" | sha256sum -c
tar xzf llama.tar.gz
LLAMA_DIR="$work/llama/llama.cpp-${LLAMA_COMMIT}"
cd "$LLAMA_DIR"
# In byte order whatever the build host's locale (apply-series.sh; GitHub issue #6).
bash "$work/$SRC/contrib/llama.cpp/apply-series.sh" "$LLAMA_DIR"
# 0130l: a kernel source the host builds must survive the C preprocessor in every
# define set it hands to the compiler. 0130k put directives inside backslash-continued
# macro bodies, which fails the whole file and the production decode kernel with it.
# The same matrix as tests/python/test_kernel_preproc.py; glue steps do not run it.
KCL="ggml/src/ggml-opencl/kernels/flash_attn_gqa_dpas.cl"
for kv in "-DKT=1 -DVT=2" "-DKT=0 -DVT=0"; do
  for d in "" "-DGQA_I8=1" "-DGQA_I8=1 -DGQA_ST=1" "-DGQA_V2=1" "-DGQA_PRE=1" \
           "-DGQA_PRE=1 -DGQA_PRE_BROKEN=1" "-DGQA_NOPRIV=1" \
           "-DGQA_NOPRIV=1 -DGQA_NOPRIV_BROKEN=1" "-DGQA_NOPRIV=1 -DGQA_PRE=1"; do
    if ! err=$(cpp -x c -P -DDK=256 -DGQA_SIDES=2 $kv $d "$KCL" -o /dev/null 2>&1); then
      echo "kernel does not preprocess ($kv $d): $err" >&2; exit 1
    fi
    # 0130o: a stage/store macro parameter left in the output means a body ended early
    # (a line without its continuation), which cpp accepts and the device compiler does not.
    if cpp -x c -P -DDK=256 -DGQA_SIDES=2 $kv $d "$KCL" | grep -q -w -E "dst|k0i"; then
      echo "kernel macro body ends early ($kv $d): parameter dst/k0i left after preprocessing" >&2; exit 1
    fi
  done
done
cd "$work"

# The build must be able to say which commit it is. The tarball has no .git, so
# the sha is handed in; without it the binary would report "unknown" and every
# /props answer would be unattributable.
GIT_SHA=${ARCINT_GIT_SHA:-}
[ -n "$GIT_SHA" ] || { echo "ARCINT_GIT_SHA is not set — /props would report 'unknown'" >&2; exit 1; }

cmake -S "$SRC" -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DARCINT_LLAMA=ON \
    -DARCINT_LLAMA_DIR="$LLAMA_DIR" \
    -DARCINT_WERROR=ON \
    -DARCINT_TESTS=ON \
    -DARCINT_GIT_SHA="$GIT_SHA" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF \
    -DCMAKE_INSTALL_PREFIX=/usr \
    -DCMAKE_C_FLAGS="-ffile-prefix-map=$work=." \
    -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$work=." \
    -DGGML_NATIVE=ON
# ggml turns GGML_NATIVE off by default when SOURCE_DATE_EPOCH is set (it reads that as a reproducible
# build), which left every package's ggml-cpu at the SSE2 baseline although docs/docker.md says the .deb is
# built native on its host: Flash-Next with the CPU misses decoded 45.6 against 49.4 t/s (measured-here,
# 2026-10-15). Asked for explicitly, and checked.
grep -q '^GGML_NATIVE:BOOL=ON$' build/CMakeCache.txt || { echo "GGML_NATIVE is not ON (ggml-cpu without -march=native)" >&2; exit 1; }
# A red-case or gate build is never packaged (CMakeLists.txt: ARCINT_ASSUME_KV_VIEW_WRITES restores q8_0 / q4_0
# sliding-window checkpoints without patch 0209; ARCINT_GATE_TAP and ARCINT_DFLASH_RED are test builds).
if grep -qE '^(ARCINT_ASSUME_KV_VIEW_WRITES|ARCINT_GATE_TAP):BOOL=ON$|^ARCINT_DFLASH_RED:STRING=[^0]' build/CMakeCache.txt; then
    echo "a red-case / gate build option is ON in the cache: $(grep -E '^(ARCINT_ASSUME_KV_VIEW_WRITES|ARCINT_GATE_TAP|ARCINT_DFLASH_RED)' build/CMakeCache.txt | tr '\n' ' ')" >&2
    exit 1
fi
cmake --build build -j"$(nproc)"
# the package is public: no build path (with the build user's home in it) in the binary, and two builds
# from one tarball differ no more for it
if strings -n 8 build/arcint | grep -qF "$work"; then
    echo "the build directory is in the binary: $(strings -n 8 build/arcint | grep -cF "$work") strings" >&2
    exit 1
fi

# The gates are the product. A package built from a tree whose unit tests fail
# is a package that ships a claim nobody checked. -L unit selects the whole
# device-free set (unit, roundtrip, stress, acceptance-enumeration,
# acceptance-runner) -- not just the test named "unit" -- and --no-tests=error
# turns "ctest found nothing to run" into a build failure instead of a silent
# no-op, which is what happened before the ladder was labelled at all.
( cd build && ctest --output-on-failure --no-tests=error -L unit )

ROOT="$work/pkgroot"
mkdir -p "$ROOT/DEBIAN" "$ROOT/usr/share/doc/arcint" "$ROOT/usr/share/arcint"
DESTDIR="$ROOT" cmake --install build >/dev/null

[ -x "$ROOT/usr/bin/arcint" ] || { echo "MISSING: /usr/bin/arcint" >&2; exit 1; }
# llama.cpp is a static subproject: none of its install rules may land in the
# package (headers, static libraries, CMake and pkg-config files).
STRAY=$(cd "$ROOT" && find . -path ./usr/include -prune -print -o \( -name '*.a' -o -name '*.pc' -o -path '*/cmake/*' -o -name 'libggml*' -o -name 'libllama*' \) -print)
[ -z "$STRAY" ] || { echo "llama.cpp-Installationsreste im Paket:" >&2; echo "$STRAY" >&2; exit 1; }
# The binary carries the engine (its OpenCL kernels are embedded).
# No pipe: `strings | grep -q` takes SIGPIPE under pipefail (see the ldd
# probe below).
# the binary itself: a red-case or gate build says so in a string (/props build.red_case, the load lines)
if grep -qaE 'RED-CASE BUILD|GATE TAP BUILD' "$ROOT/usr/bin/arcint"; then
    echo "the binary is a red-case / gate build (RED-CASE BUILD / GATE TAP BUILD string): not packaged" >&2; exit 1
fi
grep -qa kernel_mul_mm_kq2d_q4_K_i8 "$ROOT/usr/bin/arcint" || {
    echo "the libllama engine is missing from the binary (ARCINT_LLAMA?)" >&2; exit 1; }
# The result of GGML_NATIVE=ON, not only the ask: this host is the target host, so a ggml-cpu dot product
# without AVX2 here is the SSE-only ggml-cpu of the packages before 0.7.12 (0 ymm registers in 0.7.11's,
# 58 in a native build). A ggml-cpu function, because the CPU miss rows carry AVX2 in any build. Captured
# once (no pipe, see the ldd probe).
DIS=$(objdump -d --no-show-raw-insn --disassemble=ggml_vec_dot_q4_K_q8_K "$ROOT/usr/bin/arcint")
case "$DIS" in
    *"%ymm"*) ;;
    *) echo "ggml_vec_dot_q4_K_q8_K without AVX2 (ggml-cpu without -march=native)" >&2; exit 1 ;;
esac
unset DIS

# The binary must resolve its libraries by itself (the unit file carries no
# LD_LIBRARY_PATH): prove it here, where it is cheap, not minutes into a model
# load on the target host. Captured once and matched twice: `ldd | grep -q`
# under `set -o pipefail` takes SIGPIPE when grep exits at its first match,
# and the script dies with 141 after a full build, with no message.
LDD_OUT=$(ldd "$ROOT/usr/bin/arcint")
case "$LDD_OUT" in
    *"not found"*)
        echo "ungeloeste Bibliotheken:" >&2
        printf '%s\n' "$LDD_OUT" | grep "not found" >&2
        exit 1 ;;
esac
# The retired engine's runtime must not come back through a stale build cache.
case "$LDD_OUT" in
    *openvino*|*libtbb*)
        echo "the binary links OpenVINO (removed in 0.8.0)" >&2
        printf '%s\n' "$LDD_OUT" >&2
        exit 1 ;;
esac
# TLS (-DARCINT_TLS=ON, --tls-cert/--tls-key) is an extra arm, not this recipe:
# the package must not have picked OpenSSL up, or its Depends would be wrong.
case "$LDD_OUT" in
    *libssl*|*libcrypto*)
        echo "the binary links OpenSSL: this package build must use ARCINT_TLS=OFF (--tls-* is an extra arm)" >&2
        printf '%s\n' "$LDD_OUT" >&2
        exit 1 ;;
esac

# The unit TEMPLATE comes from `cmake --install` since 0.2.2, not from a copy
# here: two places installing the same file is how the packaged unit and the
# source unit drift apart. It stays a template — a package must not write into
# a user's ~/.config, and on a managed host that directory belongs to the unit
# manager. Assert it landed, because a silently missing unit turns into a
# puzzled operator on the target host.
for f in arcint.service arcint-vlm.service arcint-tts.service tts_enrol.py; do
    [ -f "$ROOT/usr/share/arcint/$f" ] || {
        echo "MISSING: /usr/share/arcint/$f — does CMake no longer install the template?" >&2
        exit 1; }
done
# The separate env file is gone as of 0.2.2 (flags are literal in ExecStart, so
# a unit manager and a journal can both see the port). If it comes back, it has
# to be installed by CMake too, not by this recipe.
if [ -e "$SRC/packaging/arcint.env" ]; then
    echo "packaging/arcint.env is back — check the CMake install rule" >&2
    exit 1
fi
for f in README.md llm.txt LICENSE; do
    [ -f "$SRC/$f" ] && install -m 644 "$SRC/$f" "$ROOT/usr/share/doc/arcint/"
done
cp "$HERE/debian/copyright" "$ROOT/usr/share/doc/arcint/copyright"
cp "$HERE/debian/changelog" "$ROOT/usr/share/doc/arcint/changelog.Debian"
gzip -9 -n "$ROOT/usr/share/doc/arcint/changelog.Debian"

# --apparent-size: on ZFS a freshly written tree reports its compressed/unflushed
# allocation (9 KiB for ~3 MiB), and apt shows that as the installed size.
INSTALLED_KB=$(du -sk --apparent-size "$ROOT" | cut -f1)
cat > "$ROOT/DEBIAN/control" <<EOF
Package: arcint
Version: ${PKGVER}-${PKGREL}
Section: misc
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_KB}
Depends: libc6 (>= 2.34), libstdc++6 (>= 13), libgomp1, ocl-icd-libopencl1
Recommends: intel-opencl-icd
Maintainer: Markus Fritsche <mfritsche@reauktion.de>
Homepage: https://github.com/marfrit/arcint
Description: LLM inference engine for Intel Arc GPUs
 arcint serves a short list of hybrid Qwen models (and one Mistral Small
 finetune) on the Intel Arc Pro B70, Arc Pro B60 and Arc A770 over an OpenAI-compatible
 HTTP surface. GGUF files run through libllama (llama.cpp at a pinned commit,
 compiled in) with ggml's OpenCL backend and arcint's Intel kernels; arcint
 owns the lanes, MTP speculation, context checkpoints, the expert cache's
 policy and sampling. Needs Intel's compute runtime (intel-opencl-icd) and
 the xe kernel driver.
 .
 LAN use only: no authentication, permissive CORS — the same warning class
 llama-server prints.
 .
 The systemd user unit ships as a template in /usr/share/arcint/; copy it to
 ~/.config/systemd/user/ and edit the flags in ExecStart (on a host with a unit
 manager, hand it the file rather than installing it by hand). Since 1.2.0 the
 same directory holds the vision (arcint-vlm) and speech (arcint-tts) unit
 templates and tts_enrol.py, which enrols a voice on the host: the speech API
 takes enrolled voices only, never a reference recording.
EOF

DEB_OUT=arcint_${PKGVER}-${PKGREL}_amd64.deb
dpkg-deb --root-owner-group --build "$ROOT" "$HERE/$DEB_OUT"
echo "built: $HERE/$DEB_OUT"

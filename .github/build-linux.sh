#!/bin/sh
# Builds the Linux release binaries for $1 (a target triple of this machine's
# architecture) against glibc 2.17, the oldest one Rust supports, so they run
# on every distribution since about 2014. The compiler comes from the host's
# rustup; the container only provides the old libraries and a linker.
set -eu
target=$1

# Pinned, because release builds hand the report signing key to the container.
case $target in
  x86_64-*) image=quay.io/pypa/manylinux2014_x86_64@sha256:f3ba30ce0e39cd5ace96fe94e47cb9c4218e99eb1bb51610ae7a13554759d6cd ;;
  aarch64-*) image=quay.io/pypa/manylinux2014_aarch64@sha256:9ca301a3e225feaec0fb59af402586a512dbf89d1c0db74984a7c9b60d20d1a0 ;;
  *) echo "unsupported target: $target" >&2; exit 1 ;;
esac

docker run --rm \
  -v "$(rustc --print sysroot):/rust:ro" \
  -v "$PWD:/src" -w /src \
  -e FERROBENCH_SIGNING_KEY -e CARGO_TERM_COLOR \
  "$image" \
  sh -c 'PATH="/rust/bin:/opt/rh/devtoolset-10/root/usr/bin:$PATH" cargo build --release --locked --target "$1"' sh "$target"

for binary in ferrobench ferrobench-gui; do
  needs=$(objdump -T "target/$target/release/$binary" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
  echo "$binary needs $needs"
  [ "$(printf '%s\n' GLIBC_2.17 "$needs" | sort -V | tail -1)" = GLIBC_2.17 ] || {
    echo "$binary needs a newer glibc than 2.17" >&2
    exit 1
  }
done

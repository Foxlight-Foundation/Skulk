#!/usr/bin/env bash
# Print the Dockerfile and COPY inputs at a Git revision. Only the first
# llama-cpp-python version in uv.lock is used by the wheel build.
set -euo pipefail
git ls-tree "$1" -- deployment/cuda/Dockerfile deployment/cuda/pod-start.sh \
    deployment/cuda/pod-bootstrap.sh .python-version
versions=$(git show "$1:uv.lock" | sed -n '/^name = "llama-cpp-python"$/{n;s/^version = "\(.*\)"$/\1/p;}')
test -n "$versions"
printf '%s\n' "${versions%%$'\n'*}"

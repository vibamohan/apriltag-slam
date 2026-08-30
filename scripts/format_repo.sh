#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="format"

if [[ "${1:-}" == "--check" ]]; then
  mode="check"
elif [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--check]" >&2
  exit 2
fi

if ! command -v clang-format >/dev/null 2>&1; then
  echo "Error: clang-format is not installed or not on PATH." >&2
  exit 1
fi

files=()
while IFS= read -r -d '' file; do
  files+=("$file")
done < <(
  find "$repo_root" \
    \( -path "$repo_root/.git" \
       -o -path "$repo_root/build" \
       -o -path "$repo_root/install" \
       -o -path "$repo_root/log" \
       -o -path "$repo_root/datasets" \
       -o -path "$repo_root/.pytest_cache" \) -prune \
    -o -type f \( \
      -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' \
      -o -name '*.h' -o -name '*.hh' -o -name '*.hpp' -o -name '*.hxx' \
    \) -print0
)

if [[ ${#files[@]} -eq 0 ]]; then
  echo "No C/C++ files found."
  exit 0
fi

if [[ "$mode" == "check" ]]; then
  clang-format --dry-run --Werror --style=file "${files[@]}"
  echo "Formatting check passed for ${#files[@]} files."
else
  clang-format -i --style=file "${files[@]}"
  echo "Formatted ${#files[@]} files."
fi

#!/usr/bin/env bash
# Run this script on the host machine, not inside the VM.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 USER@VM_HOST [LOCAL_DESTINATION] [REMOTE_REPOSITORY]" >&2
  echo "Example: $0 viba@192.168.1.50 ./Downloads" >&2
  exit 2
fi

vm_target="$1"
local_destination="${2:-.}"
remote_repository="${3:-/home/viba/localization}"

mkdir -p "$local_destination"

printf -v quoted_repository '%q' "$remote_repository"
remote_output="$(ssh "$vm_target" \
  "cd $quoted_repository && ./scripts/export_publication_bundle.sh")"
printf '%s\n' "$remote_output"

remote_archive="$(printf '%s\n' "$remote_output" | sed -n 's/^ARCHIVE=//p' | tail -n 1)"
if [[ -z "$remote_archive" || "$remote_archive" != /* ]]; then
  echo "The VM did not return a valid absolute archive path." >&2
  exit 1
fi

scp "$vm_target:$remote_archive" "$local_destination/"
local_archive="$local_destination/$(basename "$remote_archive")"

echo
echo "Downloaded publication bundle:"
echo "$local_archive"

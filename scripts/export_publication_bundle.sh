#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="${1:-$repo_root/exports}"
current_root="${2:-$repo_root/results/cleanup_regression_mentor_demo_20260815}"
previous_root="${3:-$repo_root/results/mentor_demo_all_pass_20260815}"

current_root="$(realpath "$current_root")"
previous_root="$(realpath "$previous_root")"
mkdir -p "$destination"
destination="$(realpath "$destination")"

for required in "$current_root/summary.txt" "$previous_root/summary.txt"; do
  if [[ ! -f "$required" ]]; then
    echo "Required result file not found: $required" >&2
    exit 1
  fi
done

python3 "$repo_root/src/tools/evaluation/visualize_executed_examples.py" "$current_root"
python3 "$repo_root/src/tools/evaluation/generate_publication_metric_figures.py" \
  "$current_root" "$previous_root" "$current_root/publication_figures"
metric_report="$current_root/metric_research/index.html"
python3 "$repo_root/src/tools/evaluation/generate_metric_research_report.py" \
  "$current_root" "$previous_root" "$metric_report"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
bundle_name="localization-publication-bundle-$timestamp"
stage_dir="$(mktemp -d -p /tmp localization-publication-export.XXXXXX)"
cleanup() {
  case "$stage_dir" in
    /tmp/localization-publication-export.*) rm -rf -- "$stage_dir" ;;
  esac
}
trap cleanup EXIT

bundle_dir="$stage_dir/$bundle_name"
mkdir -p "$bundle_dir/results" "$bundle_dir/notes" "$bundle_dir/generators"
cp -R "$current_root/publication_figures" "$bundle_dir/results/"
cp -R "$current_root/metric_research" "$bundle_dir/results/"
cp -R "$current_root/error_visualizer" "$bundle_dir/results/"
cp "$current_root/summary.txt" "$bundle_dir/results/current-summary.txt"
cp "$previous_root/summary.txt" "$bundle_dir/results/previous-summary.txt"
cp "$repo_root/notes/mentor-demo-metrics-literature-comparison-2026-08-16.md" "$bundle_dir/notes/"
cp "$repo_root/src/tools/evaluation/generate_metric_research_report.py" "$bundle_dir/generators/"
cp "$repo_root/src/tools/evaluation/generate_publication_metric_figures.py" "$bundle_dir/generators/"
cp "$repo_root/src/tools/evaluation/visualize_executed_examples.py" "$bundle_dir/generators/"

(
  cd "$bundle_dir"
  find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)

archive="$destination/$bundle_name.tar.gz"
tar -C "$stage_dir" -czf "$archive" "$bundle_name"

echo
echo "Publication bundle ready:"
echo "$archive"
echo
echo "Extract with: tar -xzf \"$archive\""
echo "ARCHIVE=$archive"

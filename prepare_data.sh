#!/usr/bin/env bash
# Download, extract, and decode all data used by VTC.
#
# Usage:
#   bash prepare_data.sh                      # everything
#   bash prepare_data.sh genvideo_val msrvtt ai_artist   # test data only
#
# Parts:
#   genvideo_100k  training set (GenVideo-100K, about 230 GB to download)
#   genvideo_val   GenVideo test set: generated test videos of GenVideo-SN and
#                  the 3-FPS real videos used for validation during training
#   msrvtt         original MSR-VTT videos, the real test videos of GenVideo-SN
#   ai_artist      AI-Artist
#
# Environment variables: DATA_ROOT (default: datasets), WORKERS (default: 8).
# Requires ffmpeg/ffprobe, wget, unzip, and the Python packages modelscope
# (for genvideo_100k) and gdown (for ai_artist).
set -euo pipefail
cd "$(dirname "$0")"

ROOT="${DATA_ROOT:-datasets}"
DL="${ROOT}/downloads"
WORKERS="${WORKERS:-8}"
if [[ $# -gt 0 ]]; then PARTS=("$@"); else
  PARTS=(genvideo_val msrvtt ai_artist genvideo_100k); fi

# Copy the released manifests (relative paths) into <ROOT>/<dataset>/csv/.
install_manifests() {
  mkdir -p "${ROOT}/$1/csv"
  for archive in "manifests/$1"/*.csv.gz; do
    gunzip -c "${archive}" > "${ROOT}/$1/csv/$(basename "${archive}" .gz)"
  done
}

# Decode every native frame of <ROOT>/<dataset>/video/ into <ROOT>/<dataset>/frames/.
# Extra arguments are passed to decode_frames.py.
decode() {
  python preprocess/decode_frames.py --dataset-path "${ROOT}/$1" --workers "${WORKERS}" "${@:2}"
}

# Move <source>/<name> to <target>/<name> unless it is already there.
move_folders() {
  mkdir -p "$2"
  for folder in "$1"/*/; do
    name="$(basename "${folder}")"
    [[ -e "$2/${name}" ]] || mv "${folder}" "$2/${name}"
  done
}

genvideo_100k() {
  local source="${DL}/GenVideo-100K" video="${ROOT}/GenVideo-100K/video"
  mkdir -p "${source}" "${video}"
  modelscope download --dataset cccnju/GenVideo-100K --local_dir "${source}"
  for archive in "${source}"/*.tar.gz; do
    tar -xzf "${archive}" -C "${video}"
  done
  for name in Real I2VGEN_XL; do           # archives split into parts
    cat "${source}/${name}_part_"* | tar -xz -C "${video}"
  done
  install_manifests GenVideo-100K
  decode GenVideo-100K
}

genvideo_val() {
  mkdir -p "${DL}"
  wget -c -P "${DL}" https://modelscope.cn/datasets/cccnju/Gen-Video/resolve/master/GenVideo-Val.zip
  unzip -q -n "${DL}/GenVideo-Val.zip" -d "${DL}" -x '__MACOSX/*'
  move_folders "${DL}/GenVideo-Val/Fake" "${ROOT}/GenVideo-Val/video"
  if [[ ! -e "${ROOT}/GenVideo-Val/video/real_MSRVTT" ]]; then
    mv "${DL}/GenVideo-Val/Real" "${ROOT}/GenVideo-Val/video/real_MSRVTT"
  fi
  install_manifests GenVideo-Val
  decode GenVideo-Val
}

msrvtt() {
  mkdir -p "${DL}"
  wget -c -P "${DL}" https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip
  unzip -q -n "${DL}/MSRVTT.zip" 'MSRVTT/videos/all/*' -d "${DL}"
  python preprocess/map_msrvtt.py \
    --msrvtt-videos "${DL}/MSRVTT/videos/all" \
    --output "${ROOT}/MSRVTT/video/real_MSRVTT"
  install_manifests MSRVTT
  decode MSRVTT --encoder-time-base filter
}

ai_artist() {
  mkdir -p "${DL}" "${ROOT}/AI-Artist"
  [[ -s "${DL}/AI-Artist.zip" ]] || gdown 1l7d_qC9mtnEy5PgSPspKbRVDkkMMHS-h -O "${DL}/AI-Artist.zip"
  unzip -q -n "${DL}/AI-Artist.zip" -d "${ROOT}/AI-Artist" -x '__MACOSX/*' '*.DS_Store'
  install_manifests AI-Artist
  decode AI-Artist
}

declare -A DATASET=(
  [genvideo_100k]=GenVideo-100K [genvideo_val]=GenVideo-Val
  [msrvtt]=MSRVTT [ai_artist]=AI-Artist)
for part in "${PARTS[@]}"; do
  [[ -n "${DATASET[${part}]:-}" ]] || { echo "Unknown part: ${part}" >&2; exit 2; }
  echo "=== ${part}"
  "${part}"
  python preprocess/check_frames.py --frame-root "${ROOT}" \
    --manifests "${ROOT}/${DATASET[${part}]}"/csv/*.csv
done
echo "Data are ready in ${ROOT}/."

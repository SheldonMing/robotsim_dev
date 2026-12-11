#!/bin/bash
# 将指定目录下所有 mp4 视频从 AV1 转码为 H.264
# 用法: bash convert_to_h264.sh

set -e

DIRS=(
    # "/opt/project/robosim/real_robot_paomo_data/data_20260404_142030_del"
    "/opt/project/robosim/real_robot_paomo_data/data_20260404_160639_del"
)

for dir in "${DIRS[@]}"; do
    echo "=== Processing: $(basename "$dir") ==="
    find "$dir/videos" -name "*.mp4" -type f | while read -r f; do
        codec=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 "$f")
        if [ "$codec" = "h264" ]; then
            echo "  [SKIP] Already h264: $f"
            continue
        fi
        echo "  [CONVERT] $codec -> h264: $f"
        tmp="${f}.tmp.mp4"
        ffmpeg -nostdin -y -i "$f" -c:v libx264 -crf 18 -pix_fmt yuv420p "$tmp"
        mv "$tmp" "$f"
    done
    echo ""
done

echo "Done!"

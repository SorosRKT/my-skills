#!/usr/bin/env bash
# Chạy trong thư mục dự án (đã chép scripts/ vào đó).
#   bash run.sh setup              cài ffmpeg, cairo, font tiếng Việt, thư viện Python
#   bash run.sh voice [script.txt] tạo giọng đọc + mốc thời gian + phụ đề
#   bash run.sh preview 3 15 24    xem trước vài khung hình -> build/preview.jpg
#   bash run.sh render             render video hoàn chỉnh -> video_hoathinh.mp4
#   bash run.sh light              bản nhẹ 720p để xem trên điện thoại -> video_nhe.mp4
set -e
cd "$(dirname "$0")"
# Máy cloud đi qua proxy có chứng chỉ riêng: Edge TTS cần tin chứng chỉ đó.
[ -z "$SSL_CERT_FILE" ] && [ -f /root/.ccr/ca-bundle.crt ] && export SSL_CERT_FILE=/root/.ccr/ca-bundle.crt
case "$1" in
  setup)
    if command -v apt-get >/dev/null; then
      SUDO=""; [ "$(id -u)" != 0 ] && SUDO="sudo"
      $SUDO apt-get update -y -q
      $SUDO apt-get install -y -q ffmpeg libcairo2-dev pkg-config python3-dev fonts-noto-core fonts-dejavu-core
    fi
    python3 -m pip install -q -r requirements.txt
    fc-list | grep -qi "Noto Sans" || echo "Chưa thấy font Noto Sans: đặt FONT=\"DejaVu Sans\" trước khi chạy."
    ;;
  voice)   shift; python3 tts.py "${1:-script.txt}" ;;
  preview) shift; python3 anim.py preview "$@" ;;
  render)  python3 anim.py render ;;
  light)   ffmpeg -y -v error -i "${OUT:-video_hoathinh.mp4}" -vf scale=1280:720 -c:v libx264 -crf 27 -preset slow \
             -c:a aac -b:a 128k -movflags +faststart video_nhe.mp4 && ls -la video_nhe.mp4 ;;
  *) sed -n 2,7p "$0" ;;
esac

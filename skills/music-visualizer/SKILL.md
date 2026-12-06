---
name: music-visualizer
description: >
  Dựng video nhạc kiểu lyric/visualizer cho YouTube/TikTok từ file nhạc có sẵn: nền đỏ vân + lưới,
  ảnh bìa rung theo phách + vệt sáng lướt, tiêu đề phát sáng, lời hiện dần từng dòng theo khối,
  hạt bokeh bay lên, nền trôi và sáng theo nhạc, cột sóng nhạc dạng khối.
  USE WHEN người dùng muốn làm video cho bản nhạc/remix/mashup, "lo phần video", lyric video,
  video visualizer, video nhạc TikTok/YouTube. Không dùng để làm nhạc hay tải nhạc từ YouTube.
---

# Music Visualizer

Người dùng tự làm nhạc; skill này chỉ dựng phần hình. Mẫu: `examples/preview.jpg`.
Bản 2 dựng từng khung hình bằng Python (Pillow/numpy), mã hoá song song bằng ffmpeg.

## Hiệu ứng

- Nền vân đỏ trôi chậm, sáng lên theo âm trầm, quầng đỏ hắt từ đáy, lưới mờ cố định.
- Hạt bokeh đỏ bay lên liên tục, dày hơn ở nửa dưới.
- Ảnh bìa: nảy to ~3% + rung vài pixel + loé sáng ở mỗi phách; vệt sáng chéo lướt qua định kỳ.
- Tiêu đề hồng phát sáng (tự co cho vừa), chữ viết tay "remix", dòng phụ, "Lyrics :", logo.
- Lời: khối 4 dòng, mỗi dòng quét hiện từ trái sang phải, sau đó hiện `.....`, hết khối thì mờ đi.
- Cột sóng nhạc dạng khối chia đoạn ở đáy.

Phách được dò từ năng lượng âm trầm (35–160 Hz). Nhạc thử 140 BPM: dò đúng 28/28 phách trong 12 s.

## Cần gì từ người dùng

- File nhạc (mp3/wav/m4a). Không tải nhạc từ YouTube/TikTok thay người dùng.
- Ảnh bìa (vuông là đẹp nhất; khác tỉ lệ sẽ cắt giữa). Không có thì dùng ảnh tạm.
- Tiêu đề 1–2 dòng, dòng phụ, chữ logo, chữ ký nhỏ trên bìa.
- Lời: hoặc file `.lrc` (khớp thời gian hát), hoặc danh sách câu (chia khối đều theo `block_seconds`).
- Nhắc người dùng: ảnh và nhạc phải là của họ hoặc được phép dùng.

## Cách chạy

Cần `ffmpeg`, Python 3 có `Pillow` và `numpy` (`pip install pillow numpy` nếu thiếu).

1. Tạo thư mục dự án riêng, chép nhạc + bìa (+ .lrc) vào, viết `config.json` theo `examples/config.json`.
2. Xem nhanh 1 khung hình trước (vài giây): thêm `"preview_frame": 20` (giây thứ 20) rồi chạy
   ```bash
   python3 "$HOME/.claude/skills/music-visualizer/scripts/make_video.py" config.json
   ```
   Đọc ảnh `out_t20.png` để kiểm tra chữ không tràn, đủ dấu, không đè nhau.
3. Bỏ `preview_frame`, thêm `"duration": 15` để dựng thử 15 s; cắt vài khung hình bằng
   `ffmpeg -ss 2 -t 1.5 -i out.mp4 -vf "fps=10,scale=480:-2,tile=5x3" -frames:v 1 sheet.jpg` để soi chuyển động.
4. Bỏ `duration` để dựng cả bài. Tốc độ trên máy cloud 4 nhân: ~45 khung/giây, bài 4–5 phút mất ~3–4 phút.

## Tùy chọn trong config

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `audio`, `output` | bắt buộc | Đường dẫn tương đối theo vị trí file config |
| `cover` | ảnh tạm | Ảnh bìa |
| `title` | bắt buộc | Mảng 1–2 dòng, tự co cỡ chữ |
| `tag`, `subtitle`, `lyrics_label`, `logo`, `watermark` | – | Các dòng chữ |
| `lrc` | – | File lời có mốc thời gian; ưu tiên hơn `lyrics` |
| `lyrics` | – | Danh sách câu, chia khối đều |
| `lines_per_block` | 4 | Số dòng mỗi khối |
| `line_reveal` | 0.35 | Giây để quét hiện một dòng |
| `block_seconds`, `lyrics_start`, `lyrics_loop` | 8, 0.4, true | Chỉ cho `lyrics` không có thời gian |
| `base_color`, `stripe_color`, `seed` | `#1a0406`, `#8a1220`, 7 | Màu và hình vân nền |
| `particles`, `particle_speed` | 110, 30 | Số hạt bokeh, tốc độ bay (px/giây) |
| `sweep_every`, `sweep_duration` | 4.0, 1.1 | Chu kỳ và độ dài vệt sáng trên bìa |
| `bars` | 72 | Số cột sóng nhạc |
| `start`, `duration` | 0, cả bài | Dựng một đoạn (giây) |
| `preview_frame` | – | Chỉ xuất 1 ảnh PNG tại giây này |
| `size`, `fps`, `crf`, `preset`, `workers` | 1920×1080, 30, 20, veryfast, số nhân | Thông số xuất |

## Giới hạn hiện tại

- Chỉ khung ngang 16:9. Bản dọc 9:16 cho TikTok cần thêm bố cục riêng.
- Claude không nghe/xem được kết quả: dựa vào khung hình cắt ra và góp ý của người dùng.

## Ghi chú cải tiến

Sau mỗi lần làm, nếu người dùng góp ý (màu, vị trí, hiệu ứng), cập nhật script/mục này trong repo
`my-skills` rồi push, để phiên sau dùng bản đã chỉnh.

Font: Montserrat và Dancing Script, giấy phép SIL OFL (xem `scripts/fonts/OFL-*.txt`).

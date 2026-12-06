---
name: music-visualizer
description: >
  Dựng video nhạc kiểu lyric/visualizer cho YouTube/TikTok từ file nhạc có sẵn: nền đỏ vân + lưới,
  ảnh bìa bo góc, tiêu đề chữ phát sáng, lời bài, hạt sáng bay lên, cột sóng nhạc chạy theo nhạc.
  USE WHEN người dùng muốn làm video cho bản nhạc/remix/mashup, "lo phần video", lyric video,
  video visualizer, video nhạc TikTok/YouTube. Không dùng để làm nhạc hay tải nhạc từ YouTube.
---

# Music Visualizer

Người dùng tự làm nhạc; skill này chỉ dựng phần hình. Mẫu tham khảo: `examples/preview.png`.

## Cần gì từ người dùng

- File nhạc (mp3/wav/m4a). Không tải nhạc từ YouTube/TikTok thay người dùng.
- Ảnh bìa (vuông là đẹp nhất; ảnh khác tỉ lệ sẽ được cắt giữa). Không có thì dùng ảnh tạm.
- Tiêu đề (1–2 dòng), dòng phụ (ca sĩ / remix), vài câu lời, chữ logo, chữ ký nhỏ trên bìa.
- Nhắc người dùng: ảnh và nhạc phải là của họ hoặc được phép dùng.

## Cách chạy

Cần `ffmpeg`, Python 3 có `Pillow` và `numpy` (`pip install pillow numpy` nếu thiếu).

1. Tạo thư mục dự án riêng, chép file nhạc + bìa vào, viết `config.json` theo `examples/config.json`.
2. Chạy:
   ```bash
   python3 "$HOME/.claude/skills/music-visualizer/scripts/make_video.py" config.json
   ```
3. Xem thử trước khi render cả bài: thêm `"duration": 15` vào config, rồi cắt khung hình để kiểm tra:
   ```bash
   ffmpeg -y -ss 5 -i out.mp4 -frames:v 1 frame.png
   ```
   Đọc `frame.png` (ảnh) để tự kiểm tra bố cục: chữ không tràn, dấu tiếng Việt đủ, không đè lên nhau.
4. Bỏ `duration` rồi render bản đầy đủ. Tốc độ khoảng 1.4× thời gian thực ở 1080p trên máy cloud.

## Tùy chọn trong config

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `audio`, `output` | bắt buộc | Đường dẫn tương đối theo vị trí file config |
| `cover` | ảnh tạm | Ảnh bìa |
| `title` | bắt buộc | Mảng 1–2 dòng, tự co cỡ chữ cho vừa |
| `tag` | – | Chữ viết tay nghiêng cạnh dòng tiêu đề cuối (vd "remix") |
| `subtitle`, `lyrics`, `lyrics_label`, `logo`, `watermark` | – | Các dòng chữ |
| `base_color`, `stripe_color` | `#1a0406`, `#8a1220` | Màu nền và màu vân (đổi tông xanh/tím... ở đây) |
| `seed` | 7 | Đổi để có hình vân khác |
| `particles`, `particle_speed` | 70, 28 | Số hạt sáng, tốc độ bay (px/giây) |
| `size`, `fps`, `crf`, `preset` | 1920×1080, 30, 20, veryfast | Thông số xuất |
| `duration` | cả bài | Giới hạn giây, dùng khi xem thử |

## Giới hạn hiện tại

- Lời bài là chữ tĩnh (giống mẫu), chưa chạy theo thời gian. Muốn lời chạy theo nhạc thì cần file
  lời có mốc thời gian (.lrc) và phải bổ sung vào script.
- Chỉ khung ngang 16:9. Bản dọc 9:16 cho TikTok cần thêm bố cục riêng.
- Claude không nghe/xem được kết quả; dựa vào khung hình cắt ra và phản hồi của người dùng để chỉnh.

## Ghi chú cải tiến

Sau mỗi lần làm, nếu người dùng góp ý (màu, vị trí, hiệu ứng), cập nhật script/mục này trong repo
`my-skills` rồi push, để phiên sau dùng bản đã chỉnh.

Font: Montserrat và Dancing Script, giấy phép SIL OFL (xem `scripts/fonts/OFL-*.txt`).

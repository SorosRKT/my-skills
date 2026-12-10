---
name: horror-story-video
description: >
  Làm video truyện ma hoạt hình 2D tiếng Việt cho YouTube/TikTok, vẽ hoàn toàn bằng code (pycairo):
  viết truyện → giọng đọc AI (Edge TTS) → vẽ cảnh động theo từng câu → phụ đề in vào hình →
  nhạc nền u ám + hiệu ứng âm thanh → render. Phong cách phẳng tông đêm (xanh xám, đèn vàng, nhấn cam),
  có trăng, sương, rặng tre, cau, nhà dân, người đàn bà áo bà ba, bàn thờ, nghĩa trang, điện thoại app xe ôm.
  USE WHEN người dùng muốn làm video truyện ma / truyện kinh dị / kiêng kị dân gian dạng hoạt hình,
  "làm video kiểu kênh truyện ma", "làm thử 1 phút", "làm bản dài 20-25 phút", hoặc gửi kịch bản truyện ma
  để dựng video. Không dùng ảnh AI, không dùng ảnh tĩnh zoom.
---

# Video truyện ma hoạt hình 2D (vẽ bằng code)

Mẫu có sẵn: truyện **"Đừng dạ"** (11 câu, ~80 giây). Xem `examples/preview-dung-da.jpg` cho phong cách,
`examples/script-dung-da.txt` cho kịch bản mẫu.

## Điều người dùng đã chốt (đừng làm khác)

- Video phải là **hoạt hình chuyển động**, không phải ảnh tĩnh rồi zoom ra vào. Cảnh nào cũng có thứ chuyển động.
- **Không dùng ảnh AI**: vẽ hết bằng pycairo để không tốn tiền và không lệch phong cách giữa các cảnh.
- Chỉ học **phong cách** kênh mẫu, không chép nhân vật, logo hay câu nhận diện của kênh khác.
  Kênh mình có câu mở đầu, nhân vật và logo riêng (logo "ĐỪNG DẠ" ở hàm `badge()`, đổi theo kênh).
- **Render trên phiên cloud**, không render trên máy người dùng: render ăn 100% CPU, người dùng đã phàn nàn.
- Luôn gửi thêm **bản nhẹ 720p** (`bash run.sh light`, ~7 MB/phút rưỡi) để xem trên điện thoại; bản 1080p ~45 MB.
- Phiên cloud mất file khi chuyển phiên: cuối việc, đóng gói code của truyện (zip) gửi người dùng hoặc commit lại.

## Bắt đầu một truyện

```bash
mkdir -p ~/truyen-moi && cp -r <thư mục skill này>/scripts/* ~/truyen-moi/ && cd ~/truyen-moi
cp <thư mục skill này>/examples/script-dung-da.txt script.txt   # rồi viết truyện mới đè lên
bash run.sh setup
bash run.sh voice
bash run.sh preview 3 13 24 39 46 51 64 74     # -> build/preview.jpg, XEM TRƯỚC KHI RENDER
bash run.sh render                              # -> video_hoathinh.mp4
bash run.sh light                               # -> video_nhe.mp4
```

Mọi file sinh ra nằm trong `build/` của thư mục dự án. `anim.py` là bản **chép riêng cho từng truyện**:
timeline `TL` và cảnh mới viết thẳng vào bản chép, không sửa bản trong skill (trừ khi thêm cảnh dùng chung).

Biến môi trường: `FONT` (font có dấu tiếng Việt, mặc định Noto Sans; Windows "Segoe UI"),
`VOICE` (mặc định `vi-VN-NamMinhNeural`, nữ `vi-VN-HoaiMyNeural`), `WORKERS` (số tiến trình render),
`OUT` (tên file ra).

Thời gian render: máy cloud 4 nhân ~6 phút cho 80 giây video (cảnh chi tiết); máy 16 nhân ~1–2 phút.
Truyện 25 phút ≈ 20 lần lâu hơn: chạy nền (`run_in_background`) và báo người dùng.

## Viết truyện (`script.txt`)

- Mỗi dòng = một câu đọc = một dòng phụ đề (8–20 từ, dài thì tự xuống 2 hàng).
- Cấu trúc: câu kiêng kị dân gian → câu mở đầu riêng của kênh → bối cảnh nhân vật → điềm lạ → dồn cao trào →
  cú twist cuối qua chi tiết đời thường (app, tin nhắn, ảnh, đánh giá năm sao).
- Viết số bằng chữ ("hai giờ sáng").
- Truyện 20–25 phút cần ~250–350 dòng và ~15–25 hàm cảnh, dùng lại cảnh với tham số khác.

## Gắn cảnh vào câu (`TL` trong `anim.py`)

`S[i]`/`E[i]` là giây bắt đầu/kết thúc của dòng `i` (đếm từ 0); `split(i, 0.4)` là điểm 40% của dòng `i`
để cắt cảnh giữa câu. Mỗi mục `(giây_bắt_đầu, giây_kết_thúc, hàm_vẽ)`, hàm nhận `(c, t, T)`:
`t` = giây trôi qua trong cảnh, `T` = độ dài cảnh. `END` là độ dài video (có thể kéo dài sau câu cuối
cho cảnh kết, như `window_tail`). Mốc tiếng "ting"/rung/"đùng" ở cuối file (`ping_t, buzz_t, hit_t`).

## Cảnh có sẵn

| Hàm | Cảnh |
|---|---|
| `road_forward(c,t,T,speed)` | Đường đêm nhìn thẳng: trăng, rặng tre/cau, cột đèn và bụi tre trôi về phía người xem, sương. `speed` 3 = phóng nhanh, âm = lùi (trong gương) |
| `bulb` | Phòng cũ: bóng đèn đung đưa có thiêu thân bay quanh, cửa sổ có trăng + tre, rèm bay; cuối cảnh đèn chập chờn rồi tắt |
| `ride_side(c,t,T,passenger,cold_from,speed)` | Xe máy chạy ngang: núi xa, 2 lớp cây + nhà sáng đèn trôi lệch tốc độ, dây điện, cỏ. `passenger=1` có bà ngồi sau (chân trần lơ lửng); `cold_from` = giây lưng người lái phủ ánh lạnh + thở ra khói |
| `phone_notif` | Điện thoại nhận cuốc, nút "NHẬN CUỐC" bị bấm |
| `bridge` | Cầu Bến Đò: bóng trăng trên sông, con đò bập bềnh, lau sậy, cột đèn tắt dọc cầu; bà áo bà ba dưới cột đèn duy nhất còn sáng (không có bóng), máy quay đẩy vào |
| `mirror` | Gương chiếu hậu: đường lùi xa, yên sau trống, dấu tay nhợt hiện mờ |
| `face_close(c,t,T,mode)` | Cận mặt Hùng. `"ghost"`: mặt ma nhìn nghiêng ghé sát tai + chữ "Hùng ơi...". `"clench"`: nghiến răng, rung |
| `altar` | Bàn thờ: liễn đỏ, hoành phi, hoa cúc, nến, khói nhang; giây cuối mắt ảnh thờ mở, ánh đỏ |
| `room` | Phòng trọ: quạt quay, áo khoác treo, màn, cửa sổ ra hẻm đèn cam, điện thoại rung trên nệm |
| `phone_done(...)` | Hoàn thành chuyến: đường đi vẽ dần đổi cam tới nghĩa trang; sao, lời nhắn tự gõ, nhiễu đỏ cuối |
| `cemetery` | Nghĩa trang dưới trăng: hàng mộ có nhang khói, sương; bà đi vào giữa rồi tan |
| `window_tail` | Kết: qua song cửa thấy bà dưới đèn đầu hẻm; đèn chớp → bà đứng sát cổng |

Khối dựng dùng chung: `sky` (trời, sao, trăng, mây trôi qua trăng), `fog`, `bamboo`, `palm`, `tree_round`,
`house` (cửa sổ sáng), `scenery_layer` (dải cây/nhà lặp vô tận cho cảnh trôi ngang), `grass`, `grave`,
`draw_woman` (bà áo bà ba đứng, cúi mặt), `draw_bike` (xe + Hùng + người ngồi sau), `hung_face`,
`ghost_profile`, `phone_frame`. Hàm vẽ cơ bản: `rect, rr, circ, ell, poly, line, glow, vgrad, text, star,
with_alpha`, chuyển động: `ease, lerp, noise, hsh`.

Nhân vật cố định: **Hùng** (áo khoác xanh xám có sọc phản quang cam, mũ bảo hiểm tối viền cam, kính lật),
**bà áo bà ba** (áo kem, quần đen, chân trần, tóc búi thấp rủ che mặt, quầng sáng lạnh, không có bóng).
Truyện mới đổi nhân vật thì viết hàm mới nhưng giữ bảng màu đầu file.

## Viết cảnh mới cho đúng phong cách

- Khung 1920×1080, gốc trên trái. Vẽ nền (`sky`/`vgrad`) rồi từ xa đến gần; thêm `fog` giữa các lớp.
- Ít nhất một thứ chuyển động: máy quay đẩy chậm (`c.translate/scale` theo `ease(t/T)`), lớp cảnh trôi
  lệch tốc độ, đèn/nến chập chờn (`noise`), tóc/rèm/lau đung đưa (`sin(t)`), chữ/vật hiện đúng lúc giọng nhắc tới.
- Ma và người chết: màu nhạt, `with_alpha` 0.7–0.9, quầng sáng lạnh; chi tiết rợn nhỏ (không có bóng,
  chân không chạm đất, dấu tay, mắt ảnh thờ mở) hiệu quả hơn mặt ma to.
- Bọc `c.save()/c.restore()` quanh mọi biến đổi; không để sót đường vẽ dở (`move_to/line_to` chưa `fill/stroke`).
- Phụ đề che vùng y > 900: đặt nội dung quan trọng phía trên.
- Tóc/sợi vẽ đè lên mặt dễ thành **sọc như mã vạch**: để sợi tóc mảnh, ít, ở mép mặt.
- Luôn `preview` mốc giữa từng cảnh và tự xem ảnh trước khi render cả bài.

## Lỗi đã gặp

- **Edge TTS lỗi chứng chỉ trên cloud** (`ClientConnectorCertificateError`): proxy dùng chứng chỉ riêng.
  `run.sh` tự đặt `SSL_CERT_FILE=/root/.ccr/ca-bundle.crt`, `tts.py` dùng biến này.
- Edge TTS hay ngắt kết nối: tự thử lại 4 lần, giữ câu đã tạo; chạy lại là được. **Không truyền
  `pitch`/`rate`** cho giọng tiếng Việt; chỉnh tốc độ bằng `TEMPO` trong `tts.py`. Đổi kịch bản thì xoá `build/tts/*.mp3`.
- **YouTube chặn tải từ máy cloud** ("Sign in to confirm you're not a bot"): không lách. Muốn xem video mẫu thì
  nhờ người dùng chụp màn hình, gửi file, hoặc dùng phiên Claude chạy trên máy họ (có Claude in Chrome) để
  xem và viết mô tả phong cách rồi dán sang.
- Chữ thành ô vuông: font thiếu dấu tiếng Việt (`apt-get install fonts-noto-core`). Dấu ✓ ★ vẽ bằng hình.
- File nặng: hạt nhiễu làm tăng dung lượng; `crf 24` ở bước ghép, hoặc giảm `a = 18` trong `grain_layer`.

---
name: music-visualizer
description: >
  Dựng video nhạc kiểu lyric/visualizer cho YouTube/TikTok từ file nhạc có sẵn, có nhiều kiểu:
  "red-lyrics" (bìa trái, nền vân đỏ, lời hiện dần từng dòng) và "center-card" (bìa giữa có dải
  sóng ghi tên bài, viền mảnh vỡ nhảy theo nhạc, sóng nhạc đối xứng hai bên, nền ảnh mờ)
  và "card-lyrics" (nền đá vân + hạt vàng + chòm sao; đoạn hát bìa trái lời phải, vào drop xoáy sang bìa
  giữa có sóng sọc hai bên; intro bìa hiện từng ô pixel, nghiêng 3D) và "wide-karaoke" (bìa ngang 16:9 soi
  bóng mặt nước, lá thu rơi, tia nắng, bokeh, sóng nhạc thành đường chân trời; đoạn hát bìa thu về góc,
  lời karaoke tô màu dần ở giữa màn hình).
  USE WHEN người dùng muốn làm video cho bản nhạc/remix/mashup, "lo phần video", lyric video,
  video visualizer, video nhạc TikTok/YouTube. Không dùng để làm nhạc hay tải nhạc từ YouTube.
---

# Music Visualizer

Người dùng tự làm nhạc; skill này chỉ dựng phần hình. Dựng từng khung hình bằng Python
(Pillow/numpy), mã hoá song song bằng ffmpeg. Chọn kiểu bằng khóa `"style"` trong config.

| `style` | Mẫu | Config mẫu |
|---|---|---|
| `red-lyrics` (mặc định) | `examples/preview-red-lyrics.jpg` | `examples/config-red-lyrics.json` |
| `center-card` | `examples/preview-center-card.jpg` | `examples/config-center-card.json` |
| `card-lyrics` | `examples/preview-card-lyrics.jpg` | `examples/config-card-lyrics.json` |
| `card-lyrics` + `"theme": "night-rain"` | `examples/preview-card-lyrics-night-rain.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "moon-river"` | `examples/preview-card-lyrics-moon-river.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "amber-rain"` | `examples/preview-card-lyrics-amber-rain.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "crimson-rain"` | `examples/preview-card-lyrics-crimson-rain.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "crimson-ink"` | `examples/preview-card-lyrics-crimson-ink.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "ember-film"` | `examples/preview-card-lyrics-ember-film.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "starlight"` | `examples/preview-card-lyrics-starlight.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "mono-blinds"` | `examples/preview-card-lyrics-mono-blinds.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "mono-smoke"` | `examples/preview-card-lyrics-mono-smoke.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "sequin-night"` | `examples/preview-card-lyrics-sequin-night.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "caustic-sea"` | `examples/preview-card-lyrics-caustic-sea.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "gold-curtain"` | `examples/preview-card-lyrics-gold-curtain.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "piano-stage"` | `examples/preview-card-lyrics-piano-stage.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "ember-noir"` | `examples/preview-card-lyrics-ember-noir.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "meteor-storm"` | `examples/preview-card-lyrics-meteor-storm.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "rain-wall"` | `examples/preview-card-lyrics-rain-wall.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `card-lyrics` + `"theme": "steel-light"` | `examples/preview-card-lyrics-steel-light.jpg` | `examples/config-card-lyrics.json` + `theme` |
| `wide-karaoke` | `examples/preview-wide-karaoke.jpg` | `examples/config-wide-karaoke.json` |
| `wide-karaoke` + `"theme": "rose-mirror"` (ảnh dọc tự ghép ngang) | `examples/preview-wide-karaoke-rose-mirror.jpg` | `examples/config-wide-karaoke.json` + `theme` |
| `wide-karaoke` + `"theme": "neon-mirror"` | `examples/preview-wide-karaoke-neon-mirror.jpg` | `examples/config-wide-karaoke.json` + `theme` |

Người dùng có thể gọi theo mô tả: "kiểu Hoa Phận Ái Lưu / nền đỏ có lời" → `red-lyrics`;
"kiểu bìa giữa / viền mảnh vỡ / sóng hai bên" → `center-card`; "kiểu mashup nền đá / hạt vàng / intro pixel /
bìa trái lời phải, drop thì bìa ra giữa" → `card-lyrics`; "kiểu karaoke / lá rơi / mùa thu / bìa ngang
(thumbnail YouTube)" → `wide-karaoke`; "kiểu hồng / gương vỡ / cánh hồng / khói" → `wide-karaoke` + `rose-mirror`; "gương vỡ nhưng nền khác, không hoa lá /
đèn sân khấu / tàn lửa / sóng neon" → `wide-karaoke` + `neon-mirror`; "kiểu sông trăng / đêm mặt nước /
đom đóm / sóng dải lụa / giọt nước" → `card-lyrics` + `moon-river`; "kiểu mưa hổ phách / phố đêm đèn vàng /
lau kính mờ / sóng khung 4 cạnh / giật ảnh theo nhạc" → `card-lyrics` + `amber-rain`. Chưa rõ thì hỏi, kèm ảnh mẫu.

**Mỗi bài một diện mạo**: người dùng không muốn bài sau lặp y hệt bài trước. Bài mới thì đổi kiểu (hoặc
đổi nền/màu nhấn/hạt), chỉ giữ cách edit chung (intro → lời → drop → outro, lời khớp giọng). Muốn kiểu mới
thì thêm vào `make_video.py` như một `style` mới, không tạo skill mới.

## Kiểu `red-lyrics`

- Nền vân đỏ trôi chậm, sáng lên theo âm trầm, quầng đỏ hắt từ đáy, lưới mờ cố định.
- Hạt bokeh đỏ bay lên liên tục, dày hơn ở nửa dưới.
- Ảnh bìa: nảy to ~3% + rung vài pixel + loé sáng ở mỗi phách; vệt sáng chéo lướt qua định kỳ.
- Tiêu đề hồng phát sáng (tự co cho vừa), chữ viết tay "remix", dòng phụ, "Lyrics :", logo.
- Lời: khối 4 dòng, mỗi dòng quét hiện từ trái sang phải, sau đó hiện `.....`, hết khối thì mờ đi.
- Cột sóng nhạc dạng khối chia đoạn ở đáy.

## Kiểu `center-card`

- Nền: ảnh `background` (không có thì làm mờ ảnh bìa), làm mờ + tối viền, trôi và zoom chậm, sáng nhẹ theo nhạc.
- Thẻ bìa giữa màn hình, đáy có dải sóng cong xanh đậm ghi tên bài (`title[0]`), ca sĩ (`subtitle`),
  góc phải "Edit By" + `edit_by`. Thẻ nảy ~3.5% + rung + loé sáng ở mỗi phách.
- Viền mảnh vỡ trắng kiểu giấy xé quanh thẻ: dài/ngắn theo phổ nhạc (giữa cạnh = âm trầm, góc = âm cao),
  đổi hình mỗi 2 khung; thưa dần về phía góc.
- Sóng nhạc đối xứng hai bên: vạch trắng bo tròn, cao ở giữa thấp dần ra ngoài.
- Chấm sáng trắng trôi chậm; vòng sáng rỗng hiện rồi tắt quanh thẻ, đôi khi kèm vệt sáng mảnh.
- Logo ảnh 2 góc trên (`logo_left`, `logo_right`, PNG nền trong suốt), hoặc chữ `logo` góc trái.
- Không có lời bài.

## Kiểu `card-lyrics`

- Nền: đá vân cẩm thạch tối tự sinh (`background: "marble"`, mặc định) hoặc ảnh `background` làm mờ + tối;
  phủ lưới chấm li ti, trôi chậm, sáng theo phách. Hạt bokeh vàng bay lên + chòm sao vàng (điểm trôi, nối nhau).
- Thẻ bìa bo góc, viền góc mảnh phía trên, dải kính mờ ở đáy ghi tên bài, ca sĩ, "edit by" + tên.
- Hai bố cục, tự đổi (`layout: "auto"`):
  - đang hát: bìa trái, bên phải tiêu đề to, ca sĩ, "♫ LYRICS", khối lời hiện từ nhoè sang nét; câu dài tự
    xuống 2 hàng, khối dài quá khung thì cuộn lên (`lyric_rows`, mặc định 6.2 hàng);
  - không hát từ 6 s trở lên (nhạc dạo, drop, đoạn cuối): bìa giữa, sóng nhạc thanh kẻ sọc hai bên;
  - không có lời: dùng mốc vào drop để đổi bố cục;
  - sang bìa giữa bằng hiệu ứng xoáy + nhoè hướng tâm; quay lại bằng hiệu ứng phồng mắt cá.
- Intro (~4.8 s, tắt bằng `intro_anim: false`): bìa nhỏ hiện từng ô pixel từ giữa ra → phóng to, nghiêng 3D →
  chữ trên dải hiện lộn xộn từng ký tự → thu về vị trí → sóng nhạc và chữ bên phải hiện dần.
- Outro (4 s cuối): chữ mờ đi → bìa về giữa, nghiêng, thu nhỏ → tan thành ô pixel.
- Không có lời thì bên phải chỉ có tiêu đề + ca sĩ. Ép một bố cục: `layout: "lyrics"` hoặc `"center"`.
- **Giao diện (`theme`)**: giữ nguyên khung card-lyrics, đổi nền + sóng + hiệu ứng.
  - `"gold"` (mặc định): đá vân + hạt vàng + chòm sao, sóng thanh kẻ sọc, chuyển xoáy/phồng, intro ô pixel.
  - `"night-rain"`: đêm mưa xanh tím (đèn phố nhoè, quầng trăng, sương trôi, mưa 2 lớp rơi nhanh hơn ở
    đoạn căng, giọt nước đọng trên kính phủ trước cùng); sóng **chấm LED** hai bên thẻ có chấm đỉnh rơi chậm;
    chuyển bố cục bằng **nhiễu glitch** (dải ngang xô lệch, tách màu, vạch quét); intro **tia sáng quét** từ
    trên xuống làm thẻ hiện ra, chữ trên dải gõ dần; outro tia quét ngược lên. Hợp bài buồn, đêm, mưa, mùa đông.
  - `"moon-river"`: đêm sông trăng (trời chàm → xanh ngọc ở chân trời, trăng + quầng, sao, hai lớp núi xa,
    mặt nước soi bóng trời, cột bóng trăng lấp lánh từng vệt), sương là là mặt nước, đom đóm vàng chớp tắt,
    vòng sóng loang trên nước theo phách (đoạn lắng rất nhẹ); nền trôi rất ít, không nháy cả trời;
    sóng nhạc **dải lụa** (7 đường cong mềm uốn lượn hai bên thẻ, trầm sát thẻ, cao ra xa); intro **giọt nước
    rơi** → thẻ hiện theo vòng sóng loang, mép gợn; outro vòng sóng thu lại; chuyển bố cục **gợn sóng nước**
    lan từ tâm. Màu nhấn xanh ngọc `#9fe8df`. Trăng góc trên trái (`moon_xy`, mặc định [0.14, 0.17]) để không
    nằm sau chữ bên phải. Hợp bài buồn, chia tay, sông nước, đám cưới người yêu cũ.
  - `"amber-rain"` (biến tấu night-rain, tông ấm hợp ảnh bìa vàng/nâu): phố đêm mưa đèn natri nhoè (bokeh viền
    sáng, vài đèn xanh/đỏ), mặt đường ướt phản chiếu vệt dọc; mưa ấm 2 lớp + sương; giọt đọng trên kính và
    **giọt trượt** (khựng-chạy, để lại vệt nước); **đèn xe quét** chéo qua khung (lúc vào drop + 10–17 s một lần,
    giọt trên kính lấp lánh theo); **quầng đèn hổ phách** sau thẻ đập theo bass; sóng nhạc **khung** (vạch sáng toả
    từ cả 4 cạnh thẻ, trầm giữa cạnh, chấm đỉnh rơi chậm); **giật ảnh theo kick** (`punch`: zoom dồn ~4.5 % + hẫng
    nhẹ xuống + tách kênh màu, tắt ở intro/outro; `"punch": false` để tắt); chuyển bố cục **lia máy** (nhoè
    chuyển động ngang); intro **lau kính mờ**: thẻ sau lớp kính hơi nước, vệt lau ngoằn ngoèo làm lộ thẻ;
    outro hơi nước phủ lại rồi tan. Màu nhấn `#ffb15e`. Hợp bài buồn, thất tình, đêm mưa thành phố.
    Người dùng thích kiểu này (chấm 10 điểm); bài sau muốn "style amber rain" thì giữ bộ hiệu ứng, đổi tông theo ảnh bìa.
  - `"crimson-rain"`: y hệt amber-rain nhưng tông neon đỏ thẫm (nền `crimson-city`: đèn đỏ/hồng, vài đèn trắng ấm
    và xanh lạnh; mưa, sương, đèn xe ánh hồng), màu nhấn `#ff5a66`. Hợp ảnh bìa đèn đỏ. Thêm tông mới: thêm một mục
    vào `RAIN_TONES` + một tên nền `<tông>-city`.
  - `"crimson-ink"`: cùng tông đỏ thẫm của crimson-rain nhưng **bỏ mưa**, đổi hẳn bộ hiệu ứng (người dùng muốn
    "khác biệt lớn"): nền `ink-wash` (loang màu nước + vân giấy), sương mực trôi ngang, **vệt mực nở** sau thẻ theo
    phách, bụi mực bay; sóng nhạc `brush` (một dải nét cọ khô nằm ngang sát đáy khung, không ôm quanh thẻ);
    intro `paint`: các nét cọ đỏ quét qua làm lộ thẻ; outro thẻ tan thành mảng mực có viền màu nhấn; chuyển bố cục
    `inkbleed` (mực loang từ mép vào). **Không giật ảnh, không tách màu RGB, loé trắng rất nhẹ** (theme tự đặt
    `"fx": {"rgb_split": 0, "flash": 0.12}`) để lời không bị "nổ"/nhoè. Nháy theo nhạc chỉ trong `flash_ranges`
    (đoạn rap): thẻ nảy nhẹ + phủ sáng trắng + viền màu nhấn, **không động vào lời**.
  - `"ember-film"`: biến tấu từ crimson-ink cho ảnh bìa kiểu phim (Kodak, xanh rêu + đèn lửa cam): nền `ember-film`
    (xanh rêu đen, góc trên phải ửng lửa, đèn nhoè bokeh cam/xanh, hạt phim); khói ấm trôi + **tàn lửa bay lên**;
    phách mạnh làm **loé vệt lửa** (light leak) ở mép/góc khung; xước + bụi phim lấm tấm; sóng `dots` (cột chấm tròn
    hết bề ngang đáy khung, đối xứng, chấm đỉnh rơi chậm); intro `burn`: thẻ **cháy lộ ra** từ góc dưới trái (mép lửa
    vàng trắng, viền cháy sém); outro thẻ cháy rụi; chuyển bố cục `leak` (dải sáng phim lướt ngang). Không giật, không
    tách màu. Màu nhấn `#f2a65a`.
  - `"starlight"` (người dùng chọn cho bài ballad "Anh Nhớ Em"): nền `star-night` (trời đêm xanh tím, dải ngân hà
    chéo, sao li ti), atmosphere `stars` (sao lấp lánh có tia chữ thập, **sao băng** 5–11 s một lần, mây đêm trôi);
    sóng `scope` = **dao động ký**: vẽ dạng sóng THẬT của âm thanh (mono 11 kHz, cửa sổ 0.09 s, tự chỉnh biên độ theo
    độ lớn đoạn nhạc) thành đường sáng chạy hết bề ngang đáy khung, 2 vệt dư âm như màn phosphor; nháy theo nhạc =
    **vòng xung kích** bo góc lan ra từ viền thẻ ở phách mạnh (không chạm chữ); intro `spot`: đèn rọi chập chờn 2 lần
    rồi bật, vùng sáng loang từ trên làm thẻ hiện ra từ bóng tối; outro đèn chập chờn rồi tắt; chuyển bố cục `flare`
    (lens flare ngang kiểu anamorphic). Màu nhấn vàng `#f2c14e`.
  - `"steel-light"`: cùng bộ sóng/intro/outro với starlight nhưng nền `noir-grunge` (tường bê tông + song sắt mờ)
    với tia sáng thể tích xuyên khói (`noir`).
  - `"mono-blinds"` (ảnh bìa đen trắng, ballad buồn; tham khảo ánh sáng film noir): nền `mono-wall` (tường vữa
    xám than), atmosphere `blinds` (**nắng xuyên rèm lá sách** đổ sọc chéo lên tường, trôi chậm, mây che lúc sáng lúc
    mờ, **loé sáng ở phách mạnh** = kiểu nháy theo nhạc; bụi chỉ hiện trong vệt nắng; xước + bụi phim); sóng `ridge`
    (**núi xếp lớp** kiểu bìa Unknown Pleasures: 14 đường phổ của các khung vừa qua chồng từ xa tới gần, đường gần che
    đường xa, đỉnh nhô ở giữa); intro `blinds`: 12 **lá rèm lật mở** lần lượt lộ thẻ, outro lật đóng; chuyển cảnh
    `flicker` (chớp phim chiếu + khung giật dọc). Mọi thứ trắng/xám, không màu.
  - `"mono-smoke"` (ảnh bìa đen trắng): nền `mono-smoke` (đen sâu, sáng nhẹ giữa), atmosphere
    `smoke` (khói trắng dạng sợi trôi ngang, **sáng bừng ở phách mạnh**; bụi + xước phim); sóng `rays` (**tia sáng mảnh
    toả từ mép thẻ** như hào quang, dài ngắn theo phổ, đối xứng trái phải, đầu tia có chấm sáng);
    intro `blinds`, chuyển cảnh `flicker`. Sóng gắn thẻ khác: `contour` (viền gợn ôm thẻ + 2 viền dư âm),
    `rings` (9 vòng vuông đồng tâm, nhịp trống lan từ mép thẻ ra như gợn nước). Nền `mono-moon`
    + atmosphere `moonsky` (trăng tròn, mây bạc trôi) là phương án nền khác.
  - `"sequin-night"` (ảnh bìa tông xanh bạc, áo kim sa; ballad buồn): nền `sequin-night` (xanh than đậm, vân hoa
    mờ ánh xanh như vải kim sa, hàng nghìn điểm lấp lánh bạc xanh; làm mềm + tối), atmosphere `stars` (sao nhấp nháy,
    sao băng, mây đêm); sóng `swarm` (**~170 đốm đom đóm vàng bay vòng quanh thẻ**, mỗi đốm tốc độ riêng, khoảng cách
    tới mép thẻ bung ra theo phổ ở vị trí đó, lấp lánh, vệt đuôi ngắn); intro `focus` (thẻ hiện từ nhoè sâu rồi lấy
    nét, outro nhoè dần rồi tan); chuyển cảnh `defocus` (cả khung nhoè rồi rõ lại). Màu nhấn `#8fd3e8`.
  - `"caustic-sea"` (ảnh bìa xanh pastel): nền `caustic-sea` (ánh sáng đáy nước lăn tăn), atmosphere `underwater`
    (vân sáng đáy nước chảy, loé + giật theo phách, tia nắng xiên, hạt nổi lên); sóng `pearls` (**chuỗi ngọc trai ôm
    thẻ xoay chậm, phồng + bật ra theo kick, mỗi kick một vòng gợn lan ra từ mép thẻ**); intro `surface` (thẻ trồi
    lên mặt nước, outro chìm xuống); chuyển cảnh `liquid` (cả khung gợn như mặt nước).
  - `"gold-curtain"` (ảnh bìa vàng ấm): nền `sheer-curtain` (rèm voan ngược sáng), atmosphere `sheer` (nếp rèm lay,
    nắng sau rèm bừng theo phách, bụi vàng); sóng `glitter` (vành kim tuyến xoay quanh thẻ, sao 4 cánh nhấp nháy, kick
    bung ra); intro `curtain` (rèm kéo mở từ giữa, mép lấp lánh; outro khép lại); chuyển cảnh `glint` (dải nắng chéo).
  - `"piano-stage"` (ảnh bìa xanh đêm, đàn piano; ballad): nền `stage-spot` (sân khấu tối, nón đèn tĩnh từ trên,
    vũng đèn trên sàn, bụi sáng), atmosphere `stars` (**sao lấp lánh — nền người dùng chọn; đừng đổi sang
    `spotlight`**, người dùng bắt lỗi "nền của tao đâu"); sóng `notes` (**nốt nhạc bay ra từ mép thẻ rồi
    trôi lên**, vành chấm sáng mảnh); intro `stagelight` (đèn bật chớp, thẻ sáng dần; outro tắt đèn); chuyển cảnh
    `dimout` (tắt đèn sân khấu rồi sáng lại).
  - `"ember-noir"` (ảnh bìa đỏ tối, noir): nền `red-smoke` (khói đỏ rượu, **giữ yên, không bừng theo nhạc**),
    atmosphere `smokedrift` (2 lớp khói trôi đều, bụi tàn lửa li ti); sóng `embers` (**tàn lửa cam bắn ra từ mép thẻ,
    kéo vệt, bay lên tắt dần**, viền than hồng); `"punch_text": false` (**chỉ thẻ ảnh giật theo kick, cột tên bài + lời
    đứng yên**); intro `ignite` (vòng cháy lan từ tâm làm thẻ hiện ra; outro thu về); chuyển cảnh `smolder` (khói đỏ
    cuộn ngang). Sóng thử khác cùng tông: `slats` (thanh sáng nan rèm từ 2 cạnh), `heartbeat` (đường điện tim quanh thẻ).
  - `"meteor-storm"` (ảnh bìa đỏ/navy; bài chia tay "nắng và bão"): nền `sun-storm` (trái mây giông xanh tím, phải
    hoàng hôn cam, **giữ yên, không bừng theo nhạc**), atmosphere `none`; sóng `meteors` (**mưa sao băng chéo từ trên
    phải xuống quanh thẻ, đuôi thon từ trắng sang xanh/cam, quầng mờ dưới đuôi, đầu loé 4 cánh nhỏ, bụi sáng rơi theo**,
    không bay qua cột chữ); `"punch_text": false`; intro `meteor` (sao băng lao vào giữa, loé sáng, vòng sáng lan làm
    thẻ hiện; outro thẻ tan thành bụi sao trôi chéo); chuyển cảnh `starfall` (sao băng lớn lao chéo cả khung).
  - `"rain-wall"` (ảnh bìa navy đêm; bài buồn có mưa): nền `rain-wall` (tường đêm xám xanh có nét chữ viết mờ, mưa rơi
    nhẹ, ánh xanh lạnh góc trên phải, **giữ yên, không bừng theo nhạc**), atmosphere `none`; sóng `glassrain` (**cột mưa
    sáng hai bên thẻ, mỗi cột một dải phổ, mưa rơi nhanh/dài/sáng hơn khi tần số đó mạnh, chân cột có gợn nước loé theo
    kick**); `"punch_text": false`; intro `rainwash` (mưa trút xuống, thẻ hiện dần từ trên xuống theo mép nước nhỏ giọt;
    outro thẻ bị mưa rửa trôi từ trên xuống); chuyển cảnh `rainsheet` (màn mưa dày quét ngang khung, khung tối xanh, nhoè dọc).
  - Sóng gắn thẻ khác có sẵn: `bubbles`, `mirror`, `veil`, `chandelier`, `capsule`, `bokeh`, `flare`, `keys`, `tears`.
  - `"bounce"` (mặc định 1.0; các theme trên dùng 2.4): độ nảy thẻ theo nhạc. Người dùng thích nảy mạnh, có
    animation rõ; khi duyệt sóng gửi clip 6 giây (`start`/`duration`, `"intro_anim": false`) thay vì ảnh tĩnh.
  - Khi đổi nền/sóng: dựng 2–3 kiểu bằng ảnh thật (preview_frame ở đoạn điệp khúc), gửi người dùng chọn.
  - Nền thử khác: `silk-night` + atmosphere `silk` (dải lụa sáng uốn lượn), hoặc ảnh bìa phóng mờ + `silk`.
    Khi chưa chắc nền nào hợp: dựng 2–3 khung thử bằng ảnh thật, gửi người dùng chọn (họ chọn nhanh, hợp ý hơn).
  - Ghép tự do từng phần: `background` (`marble`/`night-rain`/`moon-lake`/`amber-city`/`crimson-city`/`ink-wash`/`ember-film`/`star-night`/`silk-night`/`noir-grunge`/`mono-wall`/`mono-smoke`/`mono-moon`/`sequin-night`/`caustic-sea`/`sheer-curtain`/`stage-spot`/`red-smoke`/đường dẫn ảnh), `atmosphere`
    (`gold`/`rain`/`fireflies`/`rain-glass`/`ink`/`ember`/`stars`/`silk`/`noir`/`blinds`/`smoke`/`moonsky`/`underwater`/`sheer`/`spotlight`/`smokedrift` — `fireflies` cần nền `moon-lake`), `eq_style` (`hatch`/`led`/`ribbon`/`frame`/`brush`/`dots`/`scope`/`ridge`/`contour`/`rays`/`rings`/`swarm`/`pearls`/`glitter`/`notes`/`embers`/…),
    `transition` (`warp`/`glitch`/`ripple`/`whip`/`inkbleed`/`leak`/`flare`/`flicker`/`defocus`/`liquid`/`glint`/`dimout`/`smolder`), `intro_reveal` (`pixel`/`scan`/`drop`/`wipe`/`paint`/`burn`/`spot`/`blinds`/`focus`/`surface`/`curtain`/`stagelight`/`ignite`), `punch`, `punch_text`, `bounce`, `accent`, `glow`.
  - `"flash_ranges": [[giây_đầu, giây_cuối], ...]`: đoạn (thường là rap để trống lời) cho thẻ ảnh nháy theo phách.
  - Chống đè chữ: `title_leading` (mặc định 1.26 × cỡ chữ tên bài), `lyric_step` (mặc định 60 px ở 1080p),
    `lyric_bottom` (mép dưới vùng lời, mặc định 0.95 H; 0.86 với sóng `brush`/`dots`/`scope`).
  - Bài mới dùng card-lyrics thì đổi theme so với bài trước (người dùng không muốn lặp nền/sóng/hiệu ứng).
    Muốn thêm giao diện thì thêm một mục vào `CL_THEMES` trong `make_video.py`.
  - **Thêm kiểu mới, không bỏ/thay kiểu cũ** (người dùng dặn): mỗi giao diện mới là một mục `CL_THEMES`/`WK_THEMES`
    mới + ảnh mẫu mới `examples/preview-<style>-<theme>.jpg` (ảnh giữ chỗ, không dùng ảnh/lời của người dùng);
    không ghi đè ảnh mẫu cũ, để người dùng có nhiều lựa chọn.

## Kiểu `wide-karaoke`

- Hợp với bìa ngang 16:9 (thumbnail YouTube đã có sẵn chữ tên bài). Bìa giữ nguyên tỉ lệ, không cắt vuông.
- Nền: chính ảnh bìa (hoặc `background`) nhoè mạnh, chỉnh tông ấm, tối (`background_dim`, mặc định 0.5),
  trôi chậm, sáng theo phách. Tia nắng xiên từ góc trên trái (sáng theo âm trầm), đốm bokeh ấm trôi lên.
- Lá thu rơi (`leaves`, mặc định 26): xoay, lật, đung đưa; gió giạt ngang mạnh hơn ở phách/drop.
  70% lá sau bìa, 30% lá to nhoè ở trước (như sát ống kính).
- Bố cục giữa (nhạc dạo, drop, đoạn cuối): bìa to giữa (`card_width` 960), nghiêng 3D nhẹ, bóng soi gợn sóng
  bên dưới, vệt sáng chéo lướt qua bìa mỗi 9 s; sóng nhạc thành đường chân trời ngang mép dưới bìa
  (trầm sát bìa, cao ra mép màn hình) có bóng soi; dòng chữ giãn "CA SĨ · EDIT BY TÊN" dưới cùng.
- Bố cục có lời: bìa thu về góc trên trái (`widget_width` 560), cạnh đó tên bài, ca sĩ, "edit by" chữ viết tay.
  Lời karaoke ở giữa (`lyric_y` 690, `lyric_size` 66): câu đang hát to, tô sáng dần từ trái sang phải
  theo lúc hát; câu trước nhỏ mờ ở trên, câu kế hiện mờ ở dưới từ 2.5 s trước; chuyển câu thì trượt lên.
- Đổi bố cục: bìa trượt + thu/phóng mượt 1 s, kèm nhoè phóng + dải nắng quét ngang.
- Intro: bìa ghép từ các lát ngang trượt vào xen kẽ trái/phải → chữ dưới thu dần khoảng cách.
  Outro: bìa về giữa → lát ngang trượt ra.
- Màu nhấn `accent` (mặc định `#ffb45e`, cam hổ phách).
- **Giao diện** (`theme`, khai báo trong `WK_THEMES`; mô tả ở trên là `autumn`, mặc định):
  - `autumn`: nền ảnh bìa nhoè tông ấm, lá thu, tia nắng, bokeh; sóng chân trời; intro lát ngang;
    chuyển bố cục bằng dải nắng; vệt sáng chéo lướt bìa.
  - `rose-mirror`: nền khói lụa đỏ rượu (2 lớp trôi ngược chiều), cánh hồng rơi (ít cánh trước bìa để không che
    mặt), ánh sao lấp lánh theo âm cao ở góc bìa; sóng vạch đối xứng (giữa bìa khi bố cục giữa, mép dưới khi
    có lời); intro là cảnh gương vỡ tua ngược (mảnh bay về ghép lại, vết nứt mờ rồi lành), outro gương nứt rồi
    vỡ tung; chuyển bố cục bằng vết nứt gương loé sáng + tách màu RGB.
  - `neon-mirror` (gương vỡ, nền khác, không hoa/lá): ảnh bìa nhoè tối giữ màu gốc + khói mỏng cùng tông màu nhấn,
    4 luồng **đèn sân khấu** quét qua lại (sáng theo nhạc), **tàn lửa** bay lên lập loè (vài hạt trước bìa);
    sóng **neon soi gương** (hai sợi sóng mang đối xứng qua đường ngang, biên độ theo phổ, 2 vệt dư âm trễ);
    giữ intro mảnh gương ghép + chuyển cảnh vết nứt + lấp lánh góc bìa. Màu nhấn đỏ neon `#ff4d5e` (đổi
    `accent`/`glow`/`lit` theo ảnh bìa). Hợp ảnh bìa tông đỏ/neon, bài buồn có drop mạnh.
  - Gương vỡ phải chân thật, không "nhựa" (không lưới tam giác đều, mảnh xám phẳng): vết vỡ toả từ
    điểm va chạm (tia + vòng, mảnh nhỏ ở tâm, to ở rìa), mỗi mảnh phản chiếu lệch (dời hình, sáng/tối khác),
    cạnh vát sáng/tối theo hướng đèn, mảnh lật 3D có loé sáng, nhoè chuyển động, trọng lực, mảnh gần ống
    kính to + nhoè, bụi kính lấp lánh, chớp ở điểm va chạm; vết nứt mảnh, mờ (không lưới trắng dày).
  - Ghi đè từng phần qua config: `background` (`cover-warm`/`smoke`/`cover-dark`), `falling` (`leaves`/`petals`/`embers`), `rays`,
    `sparkle` (`bokeh`/`glints`/`none`), `spectrum` (`horizon`/`wave-bars`/`neon-line`), `intro_reveal` (`slices`/`shatter`),
    `transition` (`burn`/`crack`), `shine` (`sweep`/`glint`), `accent`, `glow`, `lit`.
  - Bài mới dùng wide-karaoke thì đổi theme so với bài trước; muốn kiểu mới thì thêm mục vào `WK_THEMES`.
- **Ảnh dọc/vuông** (tỉ lệ < 1.3) tự ghép thành bìa ngang 16:9: nền kéo từ màu mép ảnh, người đặt bên trái
  (cắt phần trên `portrait_crop` 0.6 chiều cao, bớt phông hai bên `portrait_x` [0.12, 0.88], mép hoà mờ),
  tên bài bên phải. `title` là danh sách dòng; dòng `"x"` vẽ chữ viết tay màu nhấn (bài ghép 2 bài).

## Quy tắc cố định (người dùng dặn, áp dụng mọi bài)

1. **Luôn làm nét logo/ảnh bìa** trước khi dựng: ảnh nhỏ (≤ 600 px) phóng bằng Real-ESRGAN rồi trộn LANCZOS
   (0.7 AI + UnsharpMask(2, 40, 2) với logo rất nhỏ; 0.55 với ảnh thường); ảnh quá lớn thì thu về ~1000 px trước.
2. **Cần thay đổi gì, chưa chắc gì thì hỏi trước** (lời không nghe rõ, đoạn không hát, đổi kiểu/hiệu ứng lớn).
   Không bịa lời; đoạn không có trong lời người dùng đưa thì để trống.
3. **Lời bài hát và tên bài không được đè lên nhau** (kể cả dấu tiếng Việt dòng dưới chạm dòng trên): giữ
   `title_leading` ≥ 1.26, `lyric_step` ≥ 60; luôn dựng khung xem trước có dòng lời dài 2 dòng + tên bài 2 dòng
   để soi trước khi render cả bài.
4. Mỗi bài biến tấu khác bài trước (nền, sóng, hiệu ứng, intro/outro); thêm giao diện mới, không xoá kiểu cũ.
   Người dùng muốn sáng tạo thật sự: **tham khảo mẫu lyric video/visualizer trên mạng trước** rồi mới thiết kế.
   Gửi ảnh từng bước cho người dùng xem (giao diện thử → khung có lời → video); họ không ưng sẽ báo.
   Thử thoải mái, chỉ ghi vào skill kiểu người dùng ưng; không ghi chú kiểu nào bị chê.
   Bản full phải giữ **đúng nền + atmosphere người dùng đã duyệt** trong ảnh/clip thử. Trước khi dựng full, chụp 1
   khung bằng cấu hình full đặt cạnh khung đã duyệt; khác nền là sửa trước khi dựng.
5. Đoạn rap không có lời: để trống, thẻ thả trôi giữa khung (hoặc nháy theo nhạc bằng `flash_ranges` nếu người
   dùng muốn); chỉ đoạn có vocal mới chạy chữ.
6. Giao file: crf 16, cắt 400 MB, kiểm md5; báo giờ theo giờ Việt Nam. Cắt đúng tên mà `ghep.bat` của người dùng
   nhận: `split -b 400M -d -a 1 <tên>.mp4 <tên>.mp4.part` → `<tên>.mp4.part0`, `.part1`… (đuôi `.0/.1` thì bat không ghép).
   Chỉ gửi các phần video; người dùng đã có sẵn `ghep.bat`, không gửi lại. Từ 15/12/2026 người dùng dùng bản `ghep.bat` ghép được tới 99 phần; bản cũ chỉ ghép 3 phần (part0–part2), nên nếu người dùng báo file ghép bị thiếu thì hỏi họ đã thay bản mới chưa.

## Chung (mọi kiểu)

- Phách dò từ năng lượng âm trầm (35–160 Hz). Nhạc thử 140 BPM: dò đúng 28/28 phách trong 12 s.
- **Độ căng theo đoạn nhạc**: tính từ âm lượng trung bình 1.5 s. Đoạn lắng thì nảy/rung/hiệu ứng nhẹ
  (`fx.calm`), đoạn điệp khúc/drop thì mạnh. Tự dò **lúc vào drop** (độ căng vọt lên sau đoạn lắng),
  khớp vào cú trầm mạnh đầu tiên; script in ra các mốc drop để đối chiếu với người dùng.
- **Hậu kỳ chung** (học từ cách edit visualizer/lyric video phổ biến: glow, chromatic aberration theo phách,
  light leak, vignette, flash khi vào drop):
  glow/bloom phần sáng → tách màu RGB ở phách mạnh → vệt sáng ấm (lúc vào drop và mỗi 16 s ở đoạn căng)
  → loé trắng khi vào drop → tối viền → mở đầu/kết thúc mờ dần, thẻ/bìa zoom vào lúc mở đầu.
- Rung mượt bằng tổng sóng sin (không giật ngẫu nhiên từng khung).
- `center-card`: màu dải sóng tự lấy theo tông ảnh nền (`panel_top`/`panel_bottom` = `"auto"`).
- Nguyên tắc: tiết chế. Hiệu ứng mạnh chỉ ở drop; chữ phải luôn đọc được.

## Cần gì từ người dùng

- File nhạc (mp3/wav/m4a). Không tải nhạc từ YouTube/TikTok thay người dùng.
- Ảnh bìa (vuông là đẹp nhất; khác tỉ lệ sẽ cắt giữa). Không có thì dùng ảnh tạm.
- `red-lyrics`: tiêu đề 1–2 dòng, dòng phụ, chữ logo, chữ ký nhỏ trên bìa; lời bằng file `.lrc`
  (khớp thời gian hát) hoặc danh sách câu (chia khối đều theo `block_seconds`).
- `center-card`: ảnh nền (tùy chọn), tên bài, ca sĩ, tên người edit, logo PNG (tùy chọn).
- Nhắc người dùng: ảnh và nhạc phải là của họ hoặc được phép dùng.

## Cách chạy

Cần `ffmpeg`, Python 3 có `Pillow` và `numpy` (`pip install pillow numpy` nếu thiếu).

1. Tạo thư mục dự án riêng, chép nhạc + bìa (+ .lrc) vào, viết `config.json` theo config mẫu của kiểu đã chọn.
2. Xem nhanh 1 khung hình trước (vài giây): thêm `"preview_frame": 20` (giây thứ 20) rồi chạy
   ```bash
   python3 "$HOME/.claude/skills/music-visualizer/scripts/make_video.py" config.json
   ```
   Đọc ảnh `out_t20.png` để kiểm tra chữ không tràn, đủ dấu, không đè nhau.
3. Bỏ `preview_frame`, thêm `"duration": 15` để dựng thử 15 s; cắt vài khung hình bằng
   `ffmpeg -ss 2 -t 1.5 -i out.mp4 -vf "fps=10,scale=480:-2,tile=5x3" -frames:v 1 sheet.jpg` để soi chuyển động.
4. Bỏ `duration` để dựng cả bài. Tốc độ trên máy cloud 4 nhân (có hậu kỳ): 1 phút video ≈ 2–2.5 phút dựng.
   Bài 4–5 phút thì chạy nền và báo người dùng thời gian chờ.

## Khớp lời với nhạc (người dùng chỉ đưa lời, không có .lrc)

Nhạc remix to thì máy nghe trực tiếp sẽ bịa ra lời, nên phải tách giọng trước. `scripts/align_lyrics.py`:
tách giọng (Demucs) → nghe lấy mốc từng từ (faster-whisper `medium`, tiếng Việt) → khớp với lời người dùng đưa
(giữ chữ của người dùng, chỉ lấy thời gian; câu hát lặp lại cũng khớp), tự chèn câu máy nghe sót trong cùng khổ,
ngắt khối theo khổ và chỗ nghỉ dài (dòng LRC trống = ẩn lời).
```bash
pip install demucs faster-whisper
python3 "$HOME/.claude/skills/music-visualizer/scripts/align_lyrics.py" song.mp3 loi.txt song.lrc --save-json nghe.json
```
- `loi.txt`: mỗi câu một dòng, khổ cách nhau dòng trống. Sửa chữ viết tắt ("ko" → "không") và tách câu quá dài trước.
- Bài 8 phút trên 4 nhân: tách giọng ~3 phút, nghe ~8 phút. Sửa `loi.txt` rồi khớp lại nhanh bằng `--from-json nghe.json`.
- Đọc bảng in ra: câu nào khớp điểm thấp, câu "chèn câu sót", đoạn máy nghe ra lời lạ (thường là đoạn mashup
  bài khác không có trong lời) → báo người dùng. Mốc có thể lệch ~0.5 s; nhờ người dùng xem lại.
- Bài mashup/remix thường có đoạn rap hoặc câu không nằm trong lời người dùng đưa (máy nghe ra lời lạ, liền mạch).
  Không tự bịa lời: để đoạn đó không có lời (bìa ra giữa) và hỏi người dùng có muốn gửi lời đoạn đó không.
- Người dùng thường muốn đoạn rap **để trống, bìa thả trôi ra giữa như drop** (chỉ đoạn hát mới chạy chữ): để trống
  đoạn rap trong LRC (một dòng `[mm:ss.xx]` rỗng ở đầu đoạn) là bố cục tự ra giữa khi khoảng trống ≥ 6 s.
- Lời dán từ web có thể lẫn **chữ Kirin giả chữ Latin** (`у`, `Ѕ`, `Ϲ`, `а`, `о`…): đổi về chữ Việt chuẩn + NFC
  trước khi khớp, nếu không font hiện sai và máy so lời lệch.
- **Khi bảng khớp lộn xộn** (nhiều "chèn câu sót", câu nhảy khổ): thường do lời người dùng đưa có nhiều lần điệp
  khúc hơn bản mix (bản remix cắt bớt), hoặc máy nghe sót đoạn. Đừng tin LRC tự khớp; làm tay:
  1. in đoạn nghe kèm mốc từng từ trong `nghe.json` (mỗi đoạn: `[start, end, text, words]`, word = `[start, end, chữ]`);
  2. vẽ năng lượng giọng từ `nghe_vocals.wav` (RMS 0.5 s) để biết chỗ nào có hát, chỗ nào chỉ có nhạc;
  3. ghép từng câu của người dùng với mốc từ đầu câu, chỗ máy nghe sót thì đoán từ năng lượng giọng
     và lần hát lặp lại của cùng câu (khoảng cách giữa các câu giống nhau);
  4. kéo về lúc cất giọng bằng `vocal_onsets` trong `align_lyrics.py` (cửa sổ `[a-0.8, a+0.1]`);
  5. báo người dùng câu nào trong lời không có trong bản mix, và chỗ bản mix hát khác lời đưa.
- **Lời phải hiện khi ca sĩ bắt đầu hát, không được trễ** (người dùng góp ý: lời và logo hiện sau khi đã
  hát vài chữ). Đã xử lý mặc định:
  - `align_lyrics.py` dời mốc mỗi câu về điểm giọng bắt đầu (onset) trong file giọng tách:
    câu khớp lấy onset gần nhất trong `[a-1.2 s, a+0.1 s]`, câu chèn lấy onset sớm nhất trong `[a-4 s, a+0.3 s]`.
    `--save-json` giữ thêm `<json>_vocals.wav`; khớp lại không cần tách giọng bằng `--vocals vocals.wav`.
  - card-lyrics: lời hiện sớm `lyric_lead` giây (mặc định 0.35) trước mốc LRC; chuyển bố cục (intro → lời,
    giữa → lời) xong trước câu đầu ~2 s; tiêu đề/logo hiện nhanh (so le 0.08 s), mỗi câu mờ-vào 0.35 s.
  - wide-karaoke: câu kế hiện mờ từ 2.5 s trước, lên giữa sớm `lyric_lead` giây, tô sáng bắt đầu đúng lúc hát.
  - Trước khi gửi, chụp khung ở mốc câu đầu tiên sau intro và sau mỗi đoạn drop: lời phải đã hiện đủ.
  - **Không lấy luôn kết quả một lần nghe** (người dùng bắt lỗi "ca sĩ hát trước lời vào sau"): nghe lại cả bài bằng
    cửa sổ chồng nhau (28 s, bước 18 s, prompt = toàn bộ lời) trên file giọng tách, mỗi câu lấy mốc **sớm nhất** giữa
    các lần nghe (trừ chữ đầu bị kéo dài bất thường: đối chiếu bản đồ năng lượng giọng), card-lyrics dùng
    `"lyric_lead": 0.5`. Chia câu đúng như lời người dùng gửi (câu ngắn). Bỏ câu ảo kiểu "hãy đăng ký kênh…",
    "cảm ơn mọi người" ở đoạn chỉ có tiếng chặt.
- **Tô chữ karaoke phải chạy kịp giọng** (người dùng góp ý: tô đều cả câu thì lệch giọng). Dùng LRC có mốc
  từng chữ (`[mm:ss.xx]<mm:ss.xx>chữ <mm:ss.xx>chữ ... <mm:ss.xx>`; mốc không có chữ = chữ trước dừng ở đó):
  ```bash
  python3 scripts/word_times.py song.lrc nghe.json nghe_vocals.wav song_w.lrc [chinh_tay.json]
  ```
  Renderer wide-karaoke tự nhận: trong một chữ thì tô đều từ lúc bắt đầu tới lúc hết chữ, chỗ ngân/ngắt thì
  đứng yên; tô sớm `fill_lead` (mặc định 0.06 s). Kiểm tra bảng in ra; câu Whisper nghe sai thì nghe lại
  riêng đoạn đó (có `initial_prompt` là lời câu đó, đoạn dài 10–20 s; đoạn ngắn 2–3 s nó hay bịa
  "hãy subscribe…") rồi ghi tay vào `chinh_tay.json`. Mốc chữ đầu đoạn của Whisper có thể sớm cả 2 s
  (đặt vào chỗ ngân của câu trước): soi năng lượng giọng 50 ms quanh chữ đầu mỗi câu.
- **Đoạn drop cắt giọng (vocal chop)**: bản remix hay hát dở câu rồi vào drop để tạo điểm nhấn (vd "Cành hồng
  còn hương, người đời…" rồi ngắt). Chỉ hiện đúng phần được hát; nghe kỹ từng cụm giọng trong drop.
  Giọng chop qua hiệu ứng thì Whisper nghe bậy: so dạng âm (MFCC + DTW, `librosa.sequence.dtw` subseq)
  của từng cụm với chỗ câu đó được hát đầy đủ để biết cụm đó là phần nào của câu.

## Ảnh nhỏ / mờ: phóng to bằng AI (tuỳ chọn)

Ảnh bìa dưới ~700 px (hoặc ảnh nền dưới 1920 px) sẽ mờ khi phóng. Trước khi dựng, phóng bằng
Real-ESRGAN x4plus (chạy CPU; bìa ~30 s, nền 1280×720 ~2 phút trên 4 nhân):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install spandrel
curl -L -o RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
python3 "$HOME/.claude/skills/music-visualizer/scripts/upscale.py" cover.png cover_hd.png --model RealESRGAN_x4plus.pth --max 1400
```
Dùng `cover_hd.png` trong config. Torch cài mất ~800 MB; hỏi người dùng trước khi cài trên máy họ.
Ảnh AI phóng có thể làm da mịn hơn ảnh gốc — cho người dùng xem so sánh.

## Tùy chọn trong config

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `style` | `red-lyrics` | Kiểu video: `red-lyrics` hoặc `center-card` |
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
| `particles`, `particle_speed` | 110/55, 30/12 | Số hạt, tốc độ bay (px/giây) — red-lyrics/center-card |
| `sweep_every`, `sweep_duration` | 4.0, 1.1 | Chu kỳ và độ dài vệt sáng trên bìa |
| `bars` | 72 | Số cột sóng nhạc (`red-lyrics`) |
| `background`, `background_blur`, `background_dim`, `background_zoom` | bìa, 14/28, 0.78, 0.03 | Nền (`center-card`); `card-lyrics`: `marble` hoặc ảnh |
| `edit_label`, `edit_by` | "Edit By", – | Chữ góc phải dải sóng (`center-card`) |
| `panel_top`, `panel_bottom` | `auto` | Màu dải sóng (`center-card`); `auto` = theo tông ảnh nền, hoặc mã `#rrggbb` |
| `card_size`, `shards_per_side`, `side_lines` | 695, 26, 30 | Cỡ thẻ, số mảnh vỡ mỗi cạnh, số vạch sóng mỗi bên |
| `logo_left`, `logo_right`, `logo_height` | –, –, 110 | Logo ảnh (`center-card`) |
| `layout`, `intro_anim` | auto, true | Bố cục và intro (`card-lyrics`) |
| `card_title`, `accent`, `plexus_points`, `eq_rows`, `card_size` | tên bài, `#ffcf8a`, 30, 13, 690 | Chữ trên dải bìa, màu vàng nhấn, số điểm chòm sao, số thanh sóng mỗi bên, cỡ bìa (`card-lyrics`) |
| `start`, `duration` | 0, cả bài | Dựng một đoạn (giây). `start` cũng là "intro bắt đầu từ giây X": video cắt bỏ phần trước, intro chạy từ mốc đó |
| `preview_frame` | – | Chỉ xuất 1 ảnh PNG tại giây này |
| `fx` | xem dưới | Độ mạnh hậu kỳ, ví dụ `{"flash": 0, "grain": 0.03}`; 0 = tắt |
| `size`, `fps`, `crf`, `preset`, `workers` | 1920×1080, 30, 16, fast, số nhân | Thông số xuất (crf thấp = nét hơn, file to hơn) |

Khóa trong `fx` (mặc định): `bloom` 0.35 (glow), `rgb_split` 4 (px tách màu ở phách mạnh), `leaks` 0.35
(vệt sáng ấm), `flash` 0.55 (loé trắng vào drop), `vignette` 0.35, `grain` 0 (hạt phim kiểu cũ, để tắt), `intro` 1.2 / `outro` 1.5
(giây mờ dần; `card-lyrics` mặc định intro 0.3, flash 0.3, leaks 0.25), `calm` 0.4 (độ mạnh ở đoạn lắng so với drop). Cần bớt rối thì giảm `rgb_split`,
`flash`, `leaks` trước; cần đậm hơn thì tăng `bloom`, giảm `calm`.

## Thêm kiểu mới

Mỗi kiểu là một cặp hàm `build_<kiểu>_scene` + `render_<kiểu>_frame` trong `scripts/make_video.py`,
đăng ký trong `STYLES`. Dùng chung phân tích nhạc (`bars`, `env`, `pulse`, `sc.aux`), hậu kỳ `post_fx`,
`intensity()`, `shake_xy()`, `intro_ease()` và phần dựng song song. Hàm build đặt `sc.accent` (màu vệt sáng).
Khi người dùng gửi video mẫu: cắt khung hình (`fps=10`, `tile`) để soi chuyển động, làm kiểu mới,
thêm config mẫu + ảnh preview vào `examples/`, cập nhật bảng kiểu ở trên. Xoá video mẫu sau khi xong.

## Giới hạn hiện tại

- Chỉ khung ngang 16:9. Bản dọc 9:16 cho TikTok cần thêm bố cục riêng.
- Claude không nghe/xem được kết quả: dựa vào khung hình cắt ra và góp ý của người dùng.

## Ghi chú cải tiến

Sau mỗi lần làm, nếu người dùng góp ý (màu, vị trí, hiệu ứng), cập nhật script/mục này trong repo
`my-skills` rồi push, để phiên sau dùng bản đã chỉnh.

Font: Montserrat và Dancing Script, giấy phép SIL OFL (xem `scripts/fonts/OFL-*.txt`).

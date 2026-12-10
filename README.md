# my-skills

Skill Claude Code dùng chung cho máy tính và phiên cloud.

## Cài trên máy tính (một lần)

```bash
git clone https://github.com/SorosRKT/my-skills ~/my-skills && ~/my-skills/install.sh
```

Cập nhật khi có skill mới:

```bash
git -C ~/my-skills pull && ~/my-skills/install.sh
```

## Cloud

Script cài đặt của môi trường cloud chạy:

```bash
rm -rf /tmp/my-skills && git clone --depth 1 https://github.com/SorosRKT/my-skills /tmp/my-skills && /tmp/my-skills/install.sh
```

Repo phải để Public thì script cloud mới tải được.

## Thêm skill

Tạo thư mục `skills/<tên>/` có `SKILL.md`, commit, push.

## Danh sách

| Skill | Nguồn |
|---|---|
| `web-clone` | [Jane-xiaoer/claude-skill-web-clone](https://github.com/Jane-xiaoer/claude-skill-web-clone) (MIT), đã sửa đường dẫn cho máy bất kỳ |
| `music-visualizer` | Tự viết: dựng video nhạc kiểu lyric/visualizer (ffmpeg + Pillow) |
| `horror-story-video` | Tự viết: video truyện ma hoạt hình 2D tiếng Việt, vẽ bằng code (pycairo + Edge TTS + ffmpeg) |

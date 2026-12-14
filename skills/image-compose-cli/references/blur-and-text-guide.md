# `blur` / `text` / `fonts` 参数参考与 Agent 交互指南

本手册配套 [SKILL.md](../SKILL.md)、[scripts/image_compose.py](../scripts/image_compose.py)、[scripts/install_fonts.py](../scripts/install_fonts.py) 与 [open-source-fonts.json](open-source-fonts.json)，覆盖高斯模糊、排版加文字与本机/开源字体管理。

---

## 一、`blur` 模块（确定性高斯模糊）

### 1.1 工作流：`preview` → `render`

1. **预览定位（可选，局部模糊推荐）**：
   ```bash
   python -B skills/image-compose-cli/scripts/image_compose.py blur preview \
     --original temp/<job>/base.png \
     --roi 120 80 680 420 --corner-radius 18 --feather 12 \
     --radius 18 --strength 1.0 \
     --out temp/<job>/blur_preview.png
   ```
   输出 2×2 诊断图：
   - **Panel 1**：原图 + 原图坐标标尺 + 选区蓝色高亮 + ROI/多边形红框；
   - **Panel 2**：最终有效模糊掩膜（白=模糊，黑=原图逐像素保护）；
   - **Panel 3**：模糊结果预览；
   - **Panel 4**：左右分屏前后对比（左原图 | 右模糊）。

2. **全分辨率无损渲染**：
   ```bash
   python -B skills/image-compose-cli/scripts/image_compose.py blur render \
     --recipe temp/<job>/blur_preview.json \
     --out temp/<job>/blur_final.png \
     --mask-out temp/<job>/blur_mask.png
   ```
   - 也可以跳过 `preview`，直接 `blur render --original ... --radius 16 --out ...` 一步完成全图或掩膜虚化。

### 1.2 核心参数与典型场景

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--radius` | `12.0` | 高斯模糊半径（像素，范围 `[0, 512]`）。设为 `0` 时不改动任何像素。 |
| `--strength` | `1.0` | 模糊结果与原图的混合权重（`[0, 1]`）。`0.3–0.6` 可做柔焦/轻度柔和效果。 |
| `--blend-space` | `srgb` | `srgb` 或 `linear`。强高光背景散景虚化推荐 `linear`，高光不会发灰。 |
| `--base-alpha-mode` | `source-over` | RGBA 原图默认在预乘 Alpha 下模糊防边缘发黑；`preserve` 保留原 Alpha。 |
| `--roi X0 Y0 X1 Y1` | 全画布 | 半开矩形选区；支持 `--corner-radius` 圆角矩形。 |
| `--region 'x1,y1;x2,y2;...'` | 无 | 可重复传入的多边形选区；与 `--roi` / `--mask` 同时传入时取交集。 |
| `--mask <mask.png>` | 无 | 全图尺寸单帧掩膜（白色=需要模糊；含透明通道时取亮度×Alpha，全黑不透明选 0%，透明底黑色剪影自动取 Alpha）。 |
| `--invert-mask` / `--no-invert-mask` | 关闭 | 反转选区。将主体抠图掩膜传入 `--mask` 并开启 `--invert-mask`，即可保持主体锐利、虚化全部背景。 |
| `--feather` | `0.0` | 选区边缘羽化模糊半径（像素，`[0, 512]`），消除硬切边。 |

> **防边缘伪影与无损保障**：局部模糊会自动在选区外扩 `ceil(3 * radius) + 2` 像素进行采样计算后再裁回，杜绝选区边框暗边；`render` 强制重读磁盘 PNG 并校验 `full_pixels_changed_outside_alpha == 0`。

---

## 二、`fonts` 模块与开源字体安装规范（必读）

### 2.1 设计原则：零字体二进制入仓

本仓库**不包含任何 `.ttf / .otf / .ttc` 字体文件**。字体来源分为两类：
1. **本机系统字体**：自动扫描 Windows / macOS / Linux 标准系统字体目录；
2. **精选 Google 开源字体（SIL OFL 1.1，可商用）**：元数据清单存于 [open-source-fonts.json](open-source-fonts.json)，通过官方 GitHub 仓库按需下载到**用户级目录**（不污染当前项目）：
   - Windows：`%LOCALAPPDATA%\image-compose-cli\fonts`
   - macOS：`~/Library/Fonts/image-compose-cli`
   - Linux：`~/.local/share/fonts/image-compose-cli`
   - 可通过环境变量 `IMAGE_COMPOSE_FONT_DIR` 或 `--dir` 覆盖。

### 2.2 精选开源字体预设（按下载耗时分层，1–2 分钟内完成）

官方主仓库：`https://github.com/google/fonts`（完整 CJK Release 亦见 `https://github.com/notofonts/noto-cjk/releases`）

| 预设名 (`--preset`) | 包含字体 | 实测总大小 | 常规耗时 | 适用场景 |
| --- | --- | --- | --- | --- |
| **`en`** | Inter, Roboto, Montserrat, Playfair Display, Oswald, JetBrains Mono（6 款全可变字体） | **~2.65 MB** | 2–5 秒 | 英文海报、包装标贴、UI、数据/水印 |
| **`quick`**（推荐） | Noto Sans SC（思源黑体全字重）+ 以上 6 款英文可变字体 | **~19.6 MB** | 15–45 秒 | 绝大多数中英混合排版的一站式轻快包 |
| **`zh-light`** | Noto Sans SC + ZCOOL XiaoWei（站酷小薇体）+ Ma Shan Zheng（马善政毛笔楷书） | **~28.6 MB** | 30–60 秒 | 中文黑体 + 雅致衬线 + 国风毛笔展示 |
| **`all`** | 以上全部 9 款 + Noto Serif SC（思源宋体全字重，23.96 MB） | **~55.2 MB** | 1–2 分钟 | 需要全套中英衬线/无衬线/展示/等宽字体 |

### 2.3 Agent 强制检查与询问流程（Human-in-the-loop）

当任务涉及给图片加文字时，Agent **必须严格遵循**：

1. **先检查，严禁静默下载**：
   ```bash
   python -B skills/image-compose-cli/scripts/install_fonts.py --check --lang all
   # 或使用统一 CLI：
   image-compose fonts check --lang zh
   ```
2. **向用户清晰列出并询问两个问题**：
   - 展示已检测到的**本机可用字体**（中/英文代表字体）；
   - 展示清单中**开源字体的安装状态、体积、预设包与官方 GitHub 链接**；
   - **明确询问用户**：
     1. 是直接使用某款本机字体，还是安装开源字体（以及安装哪个预设/具体字体 ID）？
     2. 如果安装开源字体，是**直连 GitHub 官方源**，还是**通过自定义镜像前缀（`--mirror`）或本地代理**下载？
3. **获得用户明确同意后再执行安装脚本**：
   ```bash
   # 直连官方源安装推荐极速包（~19.6 MB）：
   python -B skills/image-compose-cli/scripts/install_fonts.py --preset quick

   # 或按需只装单个字体：
   python -B skills/image-compose-cli/scripts/install_fonts.py --install noto-sans-sc inter

   # 或使用用户指定的镜像加速（支持前缀拼接、{url} 或 {path} 模板）：
   python -B skills/image-compose-cli/scripts/install_fonts.py --preset quick --mirror https://your-mirror.example/
   ```
4. **网络失败后的强制提示**：
   - 若下载返回 `status: "error"` 或 `"partial_error"`（含 `suggest_mirror: true`、`failed` 列表与原始 GitHub 直链），脚本会自动清理未完成的 `.part` 文件；
   - Agent 必须向用户汇报失败字体与报错原因，**主动询问是否改用 `--mirror` 镜像/配置代理重试**、由用户自行点击官方链接下载放入目标目录，或先改用已有的本机系统字体完成当前任务。

---

## 三、`text` 模块（确定性排版与透明文字贴图）

### 3.1 双模式与 2 轮闭环工作流

- **叠图模式**（传 `--original <base.png>`）：直接叠加到原图并保持未覆盖区域逐像素 0 改动；
- **独立透明贴图模式**（传 `--auto-fit` 或 `--canvas-size W H`）：导出透明底 RGBA PNG，可直接传给 `decal` 贴合到瓶身、包装、衣物等曲面上。

```bash
# 第 1 轮：生成带标尺、锚点十字、紧包围盒与安全边距线的预览图
python -B skills/image-compose-cli/scripts/image_compose.py text preview \
  --original temp/<job>/base.png \
  --text "新品上市 / NEW ARRIVAL" \
  --font noto-sans-sc --font-size 64 --weight 700 \
  --color "#FFFFFF" --stroke-width 2 --stroke-color "#000000CC" \
  --shadow-offset 0 4 --shadow-blur 8 --shadow-color "#00000099" \
  --pos-frac 0.5 0.85 --anchor mb --max-width 800 \
  --out temp/<job>/text_preview.png

# 第 2 轮：复核 text_bbox 与 clipped 状态，微调或直接全分辨率无损渲染
python -B skills/image-compose-cli/scripts/image_compose.py text render \
  --recipe temp/<job>/text_preview.json \
  --out temp/<job>/text_final.png \
  --mask-out temp/<job>/text_mask.png
```

### 3.2 多段文字布局（`--spec layout.json`）

一次调用即可排布主标题、副标题和水印，避免反复读写 PNG：

```json
{
  "original": "temp/job/base.png",
  "blend_space": "srgb",
  "layers": [
    {
      "text": "主标题",
      "font": "noto-sans-sc",
      "font_size": 72,
      "weight": 700,
      "color": "#FFFFFF",
      "pos_frac": [0.5, 0.14],
      "anchor": "mt",
      "shadow_offset": [0, 4],
      "shadow_blur": 10,
      "shadow_color": "#00000099"
    },
    {
      "text": "SUBTITLE / 2026",
      "font": "inter",
      "font_size": 28,
      "weight": 500,
      "letter_spacing": 3,
      "color": "#F0F0F0E6",
      "pos_frac": [0.5, 0.24],
      "anchor": "mt",
      "box_color": "#00000078",
      "box_padding": [18, 8],
      "box_radius": 14
    }
  ]
}
```

### 3.3 常用排版与视觉参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--text` / `--text-file` | 必填其一 | 多行文字使用真实换行符或 `--text-file`（UTF-8，Windows PowerShell 含中文或长文推荐 `--text-file` 防转义）。 |
| `--font` / `--weight` | 自动匹配 | 支持字体文件路径、开源字体 ID（如 `noto-sans-sc`、`inter`）或本机字体名；`--weight` 支持 `100–900` 或 `thin/light/regular/medium/semibold/bold/black`，对可变字体自动设置 `wght` 轴。 |
| `--pos X Y` / `--pos-frac FX FY` | 画布中心 | 锚点像素坐标或画布比例坐标（如 `0.5 0.9`）。 |
| `--anchor` | `mm` | 9 宫格锚点：`lt/mt/rt`（上）、`lm/mm/rm`（中）、`lb/mb/rb`（下）。 |
| `--max-width` / `--align` | 无 / `center` | 自动换行最大行宽（支持中英文混排断行）与多行对齐（`left/center/right`）。 |
| `--direction` / `--rotate` | `horizontal` / `0` | 横排或传统右至左竖排（`vertical`）；`--rotate` 顺时针旋转（预乘 Alpha 防黑边）。 |
| `--line-spacing` / `--letter-spacing` | `1.25` / `0` | 行距倍率（`[0.5, 5.0]`）与额外字间距像素。 |
| `--stroke-*` / `--shadow-*` / `--glow-*` | 关闭 | 描边、浮点高斯投影、外发光，可任意叠加组合。 |
| `--box-color` / `--box-padding` / `--box-radius` | 关闭 | 围绕文字紧边框的圆角半透底牌（适合标签/角标/字幕条）。 |
| `--blend-mode` / `--blend-space` | `normal` / `srgb` | 支持 `normal/multiply/screen/softlight` 与 `srgb/linear`。 |

> **关于复杂脚本连字说明**：核心引擎仅依赖 `Pillow (FreeType)`，无需 `libraqm` 即可精准处理中文、日文、韩文、拉丁文、多行自动换行、字距、竖排与可变字体字重；若目标文本为阿拉伯语/梵文等强依赖 HarfBuzz 塑形的复杂连字脚本，需在系统环境安装 `libraqm` 支持。

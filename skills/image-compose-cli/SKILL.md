---
name: image-compose-cli
description: Use when projecting decals onto curved surfaces, staging multi-subject composites, applying lossless full/masked Gaussian blur, adding deterministic atmospheric overlays (local surface flush, rising vapor wisps, warm bloom), adding typography overlays or transparent text PNGs, or checking and installing open-source Google Fonts for text rendering.
---

# Image Compose CLI（非 PS 确定性融合、高斯模糊与排版技能）

面向 AI Agent 直接用脚本操控的**纯确定性图像融合 CLI + Skill**，零重型 GUI 依赖（纯 `NumPy + Pillow`，无需 Photoshop、ImageMagick、GIMP 或 GPU 重绘）。核心原则：**只改动目标有效 Alpha 覆盖的像素，其余全画布逐像素 0 改动**；通过“诊断预览图 + 结构化 JSON 指标”支持 Agent 在 **1–3 轮内闭环调准**。

- **主 CLI 脚本**：[scripts/image_compose.py](scripts/image_compose.py)（安装后亦可使用 `image-compose` 命令）
- **独立字体检查/安装脚本**：[scripts/install_fonts.py](scripts/install_fonts.py)（纯标准库，亦可经 `image-compose fonts` 调用）
- **贴花参数与排错手册**：[references/decal-perspective-and-blending.md](references/decal-perspective-and-blending.md)
- **模糊、排版与字体指南**：[references/blur-and-text-guide.md](references/blur-and-text-guide.md)
- **开源字体清单（纯元数据，不含字体文件）**：[references/open-source-fonts.json](references/open-source-fonts.json)

---

## 当前模块与扩展路线

| 模块（子命令） | 状态 | 适用任务 |
| --- | --- | --- |
| **`decal`（`preview` / `render`）** | **可用** | 将透明 PNG 贴花（瓶身/罐体 Logo、包装标签、衣面徽记/印花、皮肤纹样/贴纸）按水平圆弧柱面与纵向抛物线微凸的透视包裹到目标曲面，叠加高光自适应融合与遮挡裁切 |
| **`stage`** | **可用** | 多主体纯色/渐变背景精确抠像（2D 双线性背景场估算＋平坦内部孔洞识别＋半透边缘颜色反解去溢色）＋ Z 轴前后交叉叠放与柔和接触投影 ＋ 统一无缝防色带渐变底图重建与高分辨率无损裁切 |
| **`blur`（`preview` / `render`）** | **可用** | 确定性浮点高斯模糊（全图、圆角 ROI、多边形选区、外部掩膜或 `--invert-mask` 背景虚化 + 边缘羽化 + `srgb/linear` + 预乘 Alpha 防黑边），选区外逐像素 0 改动 |
| **`text`（`preview` / `render`）** | **可用** | 确定性文字排版叠图或独立透明文字 PNG 导出（`--auto-fit` / `--canvas-size`，可直接喂给 `decal` 曲面贴合）；支持可变字体字重、中英文自动换行、横/竖排、字距、旋转、描边、投影、外发光、圆角底牌与多图层 `--spec` |
| **`fonts`（`check` / `list` / `install`）** | **可用** | 扫描本机系统字体并核对精选 Google 开源字体（SIL OFL 1.1）安装状态，提供官方 GitHub 下载链接、按需安装脚本与可选 `--mirror` 镜像加速 |
| **`atmosphere`（`preview` / `render`）** | **可用** | 确定性多层表面与空气氛围合成：连续局部柔彩（`flushes`）、基于原图光影的明暗交界暖边（`terminator`）、湿润表面微深与锐利水光（`wetness`）、曲面非对称高光带（`gloss`）、透镜水珠与水痕（`droplets`）、轮廓微反光（`rim`）、离体间隙断续上升细缕蒸汽（`wisps`）、暗部后景空气湿雾（`ambient_haze`）与受光柔和光晕（`bloom`），支持 `--spec`/`--recipe`、`--occluder` 保护与零像素外溢无损审计 |
| **`through-cloth`**（规划中） | 待扩展 | 隔半透薄纱/织物透纹（确定性微散射柔化 + 织物暗部乘法 + 遮挡边界） |
| **`blend` / `color-match`**（规划中） | 待扩展 | 多图层确定性混合、色温/环境光匹配、局部高光与阴影迁移 |
| **`blender-decal`**（二期后端） | 待扩展 | 当姿态超出 2D 圆柱闸门（`|yaw|>35°`、深折痕挤压、大侧转扭曲）时，无头 Blender 渲染透明贴花通道再走同一套遮挡合成 |

---

## 硬规则与避坑边界（调用前必读）

1. **禁止对插画/二次元表面使用灰度置换或单目深度图做几何位移**：插画表面的明暗是色带、阴影与线稿而非真实几何高度，喂进位移场会把细线扯出台阶与锯齿。**明暗只进光影混合，不进几何位移。**
2. **禁止默认用自由薄板样条（TPS）或局部扩散重绘代替数学贴合**：裸像素锚点误差会毁掉对称图案；局部扩散重绘在小区域易产生像素漂移并洗平原始表面质感。
3. **采样**使用预乘浮点纹理、盒式 mipmap 和分块超采样。`--supersample` 默认每轴 4 个采样，`--preview-scale` 默认放大 3 倍，两者均接受 1–16 的整数。`--blend-space linear` 在预乘、缩小、采样和模糊前将 sRGB 解码至线性空间。
4. **绝不对贴花本体做大半径羽化**：仅对显式遮挡边界（`--occluder` / `--visible-mask`）做约 `1.5 px` 微羽化；`render` 强制断言 `metrics.full_pixels_changed_outside_alpha == 0`。
5. **严守姿态闸门**：`decal` 仅覆盖正面至中度三分之四视角（`|yaw| ≤ 35°`、`|pitch| ≤ 25°`、`|roll| ≤ 30°`、无严重前折挤压）；超界返回 `pose_out_of_range`（退出码 `2`）。显式 `--allow-out-of-range` 可覆盖闸门，重放时用 `--no-allow-out-of-range` 恢复角度检查。
6. **临时与试验输出统一落盘工作目录 `temp/<job>/`**：每轮均从同一张干净原图重算，绝不把已叠加草图喂回下一轮。
7. **维护通用性红线**：维护或扩展本 CLI + Skill 时，**严禁引入任何下游项目专属资源、图片素材、二进制字体文件、私有路径、特定角色/作品名称或业务特化描述**；所有新增子命令、参数与示例须保持领域中立通用，业务特化封装仅留在调用方仓库内。
8. **加文字前必须先检查字体并询问用户（禁止静默联网下载）**：
   - 执行任何 `text` 任务前，必须先运行 `python -B skills/image-compose-cli/scripts/install_fonts.py --check --lang <zh|en|all>`（或 `image-compose fonts check`）；
   - 向用户清晰列出**本机已检测字体**与**开源字体清单状态（含风格、体积、1–2 分钟内可下完的分层预设、官方 GitHub 链接）**；
   - **明确询问用户两件事**：（1）使用本机字体还是安装指定开源字体/预设；（2）若安装开源字体，直连 GitHub 官方源还是通过自定义镜像（`--mirror`）/代理下载；
   - 若安装过程出现网络超时或失败（JSON 返回 `suggest_mirror: true`），必须向用户说明失败原因并**提示是否改用 `--mirror` 镜像/代理重试**、手动通过官方链接下载，或先改用本机系统字体。

---

## 高斯模糊与加文字标准工作流（`blur` / `text` / `fonts`）

### 1. 高斯模糊（`blur preview` → `blur render`）

```bash
# 局部或背景虚化先看 2x2 诊断图（标尺 + 选区掩膜 + 结果 + 左右分屏对比）
python -B skills/image-compose-cli/scripts/image_compose.py blur preview \
  --original temp/<job>/base.png \
  --roi 120 80 680 420 --corner-radius 16 --feather 12 --radius 18 \
  --out temp/<job>/blur_preview.png

# 确认选区与强度后全分辨率无损输出（强制校验选区外像素 0 改动）
python -B skills/image-compose-cli/scripts/image_compose.py blur render \
  --recipe temp/<job>/blur_preview.json \
  --out temp/<job>/blur_final.png \
  --mask-out temp/<job>/blur_mask.png
```

主体保持清晰、背景全虚化：将主体掩膜传给 `--mask <subject_mask.png>` 并加上 `--invert-mask --feather 6 --blend-space linear`。

### 2. 检查字体 & 询问安装开源字体（`fonts` / `install_fonts.py`）

```bash
# 第 0 步：检查本机字体与开源字体安装状态（纯本地检查，不联网）
python -B skills/image-compose-cli/scripts/install_fonts.py --check --lang all

# 仅在用户明确同意后执行安装（支持 quick ~19.6MB / en ~2.7MB / zh-light ~28.6MB / all ~55.2MB 或指定字体 ID）：
python -B skills/image-compose-cli/scripts/install_fonts.py --preset quick
# 如用户选择走镜像：
python -B skills/image-compose-cli/scripts/install_fonts.py --preset quick --mirror <MIRROR_PREFIX_OR_TEMPLATE>
```

### 3. 加文字与透明文字贴图（`text preview` → `text render`）

```bash
# 第 1 轮：生成带坐标标尺、锚点十字与文字紧包围盒的双联诊断图（中文长文推荐 --text-file）
python -B skills/image-compose-cli/scripts/image_compose.py text preview \
  --original temp/<job>/base.png \
  --text "标题示例" --font noto-sans-sc --font-size 64 --weight 700 \
  --color "#FFFFFF" --shadow-offset 0 4 --shadow-blur 8 \
  --pos-frac 0.5 0.85 --anchor mb --max-width 800 \
  --out temp/<job>/text_preview.png

# 第 2 轮：核对 JSON 中 text_bbox 与 any_clipped 后全分辨率无损出图
python -B skills/image-compose-cli/scripts/image_compose.py text render \
  --recipe temp/<job>/text_preview.json \
  --out temp/<job>/text_final.png
```

若需要把文字贴到瓶身/衣物等曲面上：去掉 `--original`，改传 `--auto-fit` 渲染出透明底 RGBA 文字 PNG，再喂给 `decal preview/render`。完整参数见 [模糊、排版与字体指南](references/blur-and-text-guide.md)。

### 4. 多层表面与空气氛围合成（`atmosphere preview` → `atmosphere render`）

```bash
# 第 1 轮：编写 JSON spec（flushes / terminator / wetness / gloss / droplets / rim / wisps / ambient_haze / bloom / occluders）并输出四宫格诊断图
python -B skills/image-compose-cli/scripts/image_compose.py atmosphere preview \
  --original temp/<job>/base.png \
  --spec temp/<job>/atmo_spec.json \
  --out temp/<job>/atmo_preview.png

# 第 2 轮：核对引导层、三通道效果热力图与左右分屏后，复用配方全分辨率无损输出（强制断言掩膜外像素 0 改动）
python -B skills/image-compose-cli/scripts/image_compose.py atmosphere render \
  --recipe temp/<job>/atmo_preview.json \
  --out temp/<job>/atmo_final.png
```

- **严格输入契约**：`atmosphere` 作为在位表面/空气滤镜仅支持 `base_alpha_mode: "preserve"`（RGBA 透明区保持逐像素不变，传 `"source-over"` 将显式报错）；各层颜色须为不透明 RGB（禁止非 255 Alpha，强度由 `strength`/`opacity` 控制）；列表类字段（`flushes`/`gloss`/`droplets`/`wisps`/`occluders`）仅允许 JSON 数组或 `null`，传入 `{}`/`0`/`""`/`false` 等非列表值均拒绝报错。
- **实用调参建议**：若底图本身已有细腻材质高光，优先用 `wetness`（微压暗漫反射＋放大原生高光峰）而非高强度大面积 `gloss` 条带；`droplets` 宜少而精、错落尺寸并避免千篇一律长尾；用 `--occluder` 或 `--mask` 保护主体焦点区域。

---

## 标准 3 轮闭环工作流（`decal` 模块）

### 第 1 轮：给松 ROI 与初估姿态，生成四宫格诊断图

- **瓶子 / 包装 / 衣服 / 道具 Logo** 用 `--surface generic`（默认，按 ROI 内投影贴花覆盖处的中位亮度衰减高光，空投影回退至整块 ROI，支持 `--ink multiply|softlight|normal|emissive`）；
- **人体皮肤 / 角色躯干曲面**用 `--surface skin`。每个上部锚点各自记录同列下缘 `lower_edge_y`。选择 `--anchor-index` 后，自动中心和下缘余量均使用该候选的下缘。检测面积 ≤ 50 像素时，查看 `skin_detected: false` 和提示，亮度统计取自实际 ROI。

```bash
python -B skills/image-compose-cli/scripts/image_compose.py decal preview \
  --original temp/<job>/base.png \
  --decal temp/<job>/logo.png \
  --surface generic \
  --roi X0 Y0 X1 Y1 \
  --yaw -18 --pitch 5 --roll -3 --bulge 0.38 --width-frac 0.60 \
  --out temp/<job>/round1_preview.png
```

读取生成的四宫格诊断图与同名 `.json`：
- **左上（Panel 1）**：原图 ROI、表面掩膜/锚点候选、遮挡轮廓与坐标标尺；
- **右上（Panel 2）**：投影 UV 弯曲网格与视觉中轴（品红竖线）；
- **左下（Panel 3）**：最终有效 Alpha；
- **右下（Panel 4）**：放大无损合成预览。

### 第 2 轮：只调出错的语义旋钮，补遮挡与高光

- 中轴偏移/倾斜 → 调 `--center CX CY`（或 `--dx-frac` / `--dy-frac`）与 `--roll`；
- 远侧收窄不够或过度 → 调 `--yaw` 与 `--bulge`（`yaw < 0` 表示表面朝画面左侧转，画面左侧为远侧收窄；`yaw > 0` 相反）；
- 水平弧线弯向不对 → 调 `--pitch`（`pitch > 0` 为略俯视，两侧微上翘；`pitch < 0` 为略仰视）；
- 前景遮挡（手、衣边、绳带、瓶盖、发丝等）→ 重复传 `--occluder 'x1,y1;x2,y2;x3,y3;...'` 或 `--visible-mask <mask.png>`；
- 高光区像浮在表面的贴纸 → 调 `--highlight-knockout` 与 `--opacity`（暗色/墨水贴图默认 sRGB `multiply`，浅色/白字印刷 Logo 用 `normal` 配高光穿透）。

### 第 3 轮：复用已确认配方 JSON 渲染无损全分辨率成图

```bash
python -B skills/image-compose-cli/scripts/image_compose.py decal render \
  --recipe temp/<job>/round2_preview.json \
  --out temp/<job>/final.png \
  --mask-out temp/<job>/final_mask.png \
  --crop-out temp/<job>/final_crop.png
```

验收检查：
1. 核对输出 JSON 中 `full_pixels_changed_outside_alpha == 0`、`uv_mirror_error`（原始贴花紧边框内、变形前的 Alpha 左右镜像平均误差）与 `surface_coverage`；
2. 必须打开 100% 全分辨率成图与 `final_crop.png` 肉眼复核中轴对齐、远侧缩短、遮挡边界与细线清晰度。

## 输入、输出与重放

原图和贴花使用单帧 8 位 RGB 或 RGBA，可见掩膜也须为单帧。坐标和预览图沿用 Pillow 解码后的像素方向，预览不应用 EXIF 旋转。ROI 右端与下端不含在内。保留 JPEG 的 DPI 时，PNG 的 `pHYs` 按每米整数像素记录，回读的 DPI 可能有舍入差异。完整格式与参数范围见[参数参考](references/decal-perspective-and-blending.md)。

RGBA 原图默认使用 `--base-alpha-mode source-over`。皮肤检测和亮度统计只使用原图 Alpha 大于零的像素。整个 ROI 全透明时，参考亮度为 0，贴花仍可正常覆盖。高光扣除按原图 Alpha 加权，乘法色晕也需要原图覆盖。预览在灰色棋盘格上显示透明度。`preserve` 保留原始 Alpha。裁图与全图保持相同通道。

每次 `render` 都重新解码写盘的 PNG，逐像素、逐通道与内存成图核对，并检查有效覆盖为零的全画布像素与原图完全一致。`--mask-out` 只控制是否导出覆盖掩膜。报告记录实际解码的原图、贴花字节及输出 PNG 的 SHA-256。写完掩膜、裁图和报告后，CLI 再次核对主图的文件身份和哈希。校验失败时回滚本次输出。

`--visible-mask` 接受全图或 ROI 尺寸。1 位、L、RGB 取亮度。LA、RGBA 取亮度乘 Alpha，乘积全零时直接取 Alpha。`--occluder-feather` 同时用于可见掩膜和遮挡多边形。`--clip-to-surface` 额外裁切到检测到的皮肤，`--no-clip-to-surface` 可关闭。默认色晕为白色乘法色调，可用 `--halo-color R,G,B`、`--halo-strength` 和 `--halo-radius` 调整。发光墨的扩散强度和半径由 `--emissive-glow`、`--emissive-glow-radius` 控制。整体 `--opacity 0` 输出与原图逐像素一致。

报告的 `recipe` 保存全精度中心、宽度和生效参数。原始配方可指定 `out`，未知参数名会报错。所有输出文件须使用互不相同的路径，并与原图、贴花、可见掩膜和配方路径区分。单独传 `--width-frac` 会重新推导宽度，单独传 `--anchor-index` 会重新选择中心。命令在 stdout 输出一个 JSON 对象。成功退出码为 `0`，输入或 I/O 错误为 `1`，姿态超界为 `2`。空投影返回成功，`metrics.rendered_bbox` 为 `null`，并附调整提示。

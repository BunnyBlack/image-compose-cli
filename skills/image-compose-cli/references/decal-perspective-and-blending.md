# `image_compose.py decal` 参数参考与视觉排错手册

本手册配套 [SKILL.md](../SKILL.md) 与 [scripts/image_compose.py](../scripts/image_compose.py)，面向 AI Agent 在 1–3 轮闭环内快速定参、排错及按场景选用预设。

---

## 一、坐标系与角度约定（避免方向调反）

图像坐标系原点在左上角（`+X` 向右，`+Y` 向下，`+Z` 指向镜头）：

| 参数 | 正值（`+`）效果 | 负值（`-`）效果 | 典型范围 |
| --- | --- | --- | --- |
| `--yaw` | 物体/表面转向画面**右侧**（画面右半侧成为远侧并透视收窄） | 物体/表面转向画面**左侧**（画面左半侧成为远侧并透视收窄） | `-35° ~ +35°` |
| `--pitch` | 镜头略**俯视**（上缘略近、下缘略窄，横向网格两端微上翘呈“笑脸弧”） | 镜头略**仰视**（下缘略近、上缘略窄，横向网格两端微下垂呈“拱桥弧”） | `-25° ~ +25°` |
| `--roll` | 画面平面**顺时针**旋转（顶部偏右、底部偏左） | 画面平面**逆时针**旋转（顶部偏左、底部偏右） | `-30° ~ +30°` |
| `--bulge` | 水平圆柱包裹强度（`0` 为平面，越大两侧弯曲包裹与透视压缩越强） | 仅接受非负值 | `0.15 ~ 0.65` |
| `--v-bulge` | 纵向微凸隆起（模拟球面或曲面轻微向前鼓起） | 纵向微凹 | `0.00 ~ 0.12` |
| `--focal-mult` | 虚拟焦距倍数（默认 `8.0` 贴合中长焦镜头；调小则近大远小透视更剧烈） | — | `4.0 ~ 12.0` |

---

## 二、常见场景推荐起手预设

| 场景 | `--surface` | `--ink` / `--blend-space` | `--opacity` | `--highlight-knockout` | `--bulge` | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| **瓶子 / 罐体 / 圆柱包装 Logo（深色）** | `generic` | `multiply` / `srgb` | `0.88–0.96` | `0.35–0.65` | `0.45–0.65` | 瓶身玻璃/金属强高光穿透效果明显 |
| **瓶子 / 包装白字或亮色不透明贴标** | `generic` | `normal` / `srgb` | `0.90–0.96` | `0.35–0.60` | `0.45–0.65` | 保留亮色饱和度，同时让强反光条穿透标签 |
| **衣服表面印花 / 徽记** | `generic` | `multiply` 或 `softlight` / `srgb` | `0.82–0.92` | `0.20–0.35` | `0.20–0.35` | 遇衣物褶皱、扣带或手臂遮挡务必补 `--occluder` |
| **二次元/插画皮肤纹样（墨水型）** | `skin` | `multiply` / `srgb` | `0.85–0.92` | `0.20–0.40` | `0.30–0.42` | 建议配 `--highlight-offset 0.02 --highlight-span 0.035` 防冷白皮被误挖 |
| **荧光标识 / 发光贴花** | `skin` 或 `generic` | `emissive` / `srgb` | `0.85–0.95` | `0.15–0.30` | `0.30–0.45` | `--emissive-glow 0.45–0.65`，高光区自动限幅防爆白 |

---

## 三、视觉排错速查表（看四宫格诊断图对症调参）

| 四宫格里看到的现象 | 根因 | 精准修正动作 |
| --- | --- | --- |
| 图案整体偏左/偏右，或像“挂歪了” | 中心点或平面倾角不对 | 在 Panel 1 按坐标标尺读出目标对称轴上下端点，调整 `--center CX CY` 与 `--roll` 使品红中轴线贯穿目标轴线 |
| 三分之四视角下，贴图显得像“正面扁贴纸” | `yaw` 方向反了，或 `yaw` / `bulge` 太小 | 确认远侧在画面哪边（左侧远则 `yaw < 0`，右侧远则 `yaw > 0`），把 `|yaw|` 调至 `15°–30°`、`bulge` 调至 `0.35–0.50` |
| 贴图边缘压到了前景遮挡物（手指、衣边、绳带、瓶盖） | 缺显式遮挡或尺寸偏大 | 轻微缩小 `--width-px`；若确需穿插遮挡，按 Panel 1 标尺坐标传入 `--occluder 'x1,y1;x2,y2;...'`（默认 `1.5 px` 边羽化） |
| 极细线条在 1× 全图里偏淡或断线 | 渲染宽度过窄（`< 110 px`）或高光衰减过狠 | 适当放大 `--width-px`、提高 `--opacity` 至 `0.90–0.95`，或降低 `--highlight-knockout` |
| 大面积浅色/白底表面上的贴图整体发虚 | 高光扣除起点过低 | 在贴花覆盖处读取普通底色与高光条的亮度，调高 `--highlight-offset`，使 `metrics.highlight_luma_range[0]` 落在两者之间。通用表面的 `highlight_reference_luma` 通常取自贴花投影范围，`surface_luma_p95` 则统计整个 ROI。 |
| 遇到大角度侧转、深度折痕挤压，怎么调 `yaw/pitch` 都不贴合 | 超出圆弧柱面与纵向抛物线模型的适用范围 | 停止硬调 2D 参数，按姿态闸门退出并交由 3D 代理网格后端处理 |

---

## 四、设计约束备忘

- **为什么不做灰度/深度置换**：写实照片里亮度大致近似凹凸，但二次元/风格化插画与高反光产品表面存在硬色块、线稿与镜面反射，直接把灰度或单目深度当位移场会把细线扯断或拽出台阶。
- **为什么默认 sRGB 正片叠底**：与 Photoshop 默认 `Multiply` 观感一致；需要线性光空间时可显式切换 `--blend-space linear`。
- **无损像素校验**。每次 `render` 都重新解码写盘的 PNG，逐像素核对内存成图的所有通道，并验证覆盖为零的像素与原图逐字节一致（`full_pixels_changed_outside_alpha == 0`）。掩膜可按需导出。

## 五、命令与配方参数

`image-compose decal preview --help` 和 `image-compose decal render --help` 列出各自支持的开关。数值必须有限，像素尺寸和坐标均指解码后的画布。JSON 字段使用下划线，例如 `halo_color` 为三个数的数组，`occluders` 为多边形数组，每个多边形包含至少三个 `[x,y]` 点。

| 参数 | 默认值与行为 |
| --- | --- |
| `--original`、`--decal` | 必填，可来自配方。支持 PNG、JPEG、TIFF、BMP、WebP、PPM 中可验证的单帧 8 位 RGB/RGBA，以及可确认为原生 8 位 RGB(A) 字节的其他单帧格式。索引色、灰度、浮点、高位深及键色透明输入会返回错误。RGB 贴花视作不透明。 |
| `--out`、`--json-out` | 主输出路径必填，可来自原始配方。报告默认为同名 `.json`，stdout 与文件包含相同 JSON。render 主图、掩膜和裁图均要求 `.png`。预览可用 PNG、JPEG、WebP、BMP 或 TIFF，需有对应的 Pillow 编码器。 |
| `--recipe` | 可传原始参数对象或含 `recipe` 的报告。配方中的未知参数名会报错。CLI 覆盖同名字段，路径相对于运行目录解析。报告保存解析后的输入路径，重放时另给输出路径。 |
| `--roi X0 Y0 X1 Y1` | 默认全图。整数半开矩形，必须位于画布内且有正面积。 |
| `--surface`、`--anchor-index` | 默认 `generic`、`0`。皮肤检测优先在中央窗口找暖色种子，找不到时搜索整个 ROI。每个锚点从正下方一行开始沿同列测量 `lower_edge_y`。自动中心位于所选锚点到其下缘的 52% 处，顶层下缘和余量也使用该候选。索引须为非负整数，超出候选数取最后一个。无候选则取 ROI 中心。 |
| `--center CX CY`、`--dx-frac`、`--dy-frac` | 显式中心使用全图坐标。偏移默认均为 0，以解析宽度为单位。重放时只指定锚点索引会重新定位中心。 |
| `--width-px`、`--width-frac` | 像素宽度优先，指水平弧面展开后的紧边框宽度。未指定时以估计跨度乘默认比例 0.55，推导宽度下限 24 px。两者都必须大于 0。只用比例覆盖配方时重新推导宽度。 |
| `--yaw`、`--pitch`、`--roll` | 默认均为 0°，闸门绝对值上限分别为 35°、25°、30°。 |
| `--allow-out-of-range` / `--no-allow-out-of-range` | 默认关闭超界许可。超界且未获许可时返回 `pose_out_of_range`。 |
| `--bulge`、`--v-bulge`、`--focal-mult` | 水平弧半角为 `bulge × 90°`，默认 0.30，最小为 0。纵向深度增加 `v_bulge × 半高 × (1 − v²)`，默认 0.04。焦距默认半宽的 8 倍，倍数范围为 [0.1, 1000000]，含两端。 |
| `--supersample`、`--preview-scale` | 每轴采样数默认 4，预览面板倍率默认 3，两者均接受 1–16 的整数。后者是 preview 开关。 |
| `--ink`、`--blend-space` | 默认 `multiply` 和 `srgb`。墨色另有 `normal`、`softlight`、`emissive`。选 `linear` 时按 sRGB 传递函数解码后再预乘、构建 mipmap、采样、模糊、混合，最后编码回 sRGB。ICC 配置随原图保存。 |
| `--base-alpha-mode` | 默认 `source-over`，按 Porter–Duff 公式合成 RGBA。选 `preserve` 时对 RGB 混色并沿用原 Alpha。 |
| `--opacity`、`--highlight-knockout` | 默认 0.88 和 0.40，范围均为 [0,1]。整体透明度为 0 时，墨色、色晕和发光均无改动。 |
| `--highlight-offset`、`--highlight-span` | 默认 0.04 和 0.08。起点为参考亮度加偏移，限制在 [0.05,0.96]。过渡宽度必须为正。通用表面取投影覆盖处的中位亮度，空投影回退到 ROI。RGBA 的 `source-over` 优先取投影内原图 Alpha 大于零的像素，再回退到整个 ROI 中有 Alpha 的像素。整个 ROI 全透明时，参考亮度、中位数和亮度百分位数均为 0。 |
| `--halo-strength`、`--halo-radius`、`--halo-color R,G,B` | 外缘色晕强度默认 0，须非负。半径默认 2.5 px，范围 0–512 px。颜色为三个 [0,1] 的 sRGB 乘法系数，默认 `1,1,1`，在不透明原图上保持原色。RGBA 的 `source-over` 按原图 Alpha 加权高光扣除和色晕，全透明底图上的色晕覆盖为零。 |
| `--emissive-glow`、`--emissive-glow-radius` | 发光墨的强度默认 0.55，须非负。半径默认 3.5 px，范围 0–512 px。发光核心直接混入亮色，周围使用滤色叠加。 |
| `--occluder`、`--visible-mask` | 默认全部可见。可重复传遮挡多边形，顶点用有限的全图坐标。单帧可见掩膜取全图或 ROI 大小，白色可见。1/L/RGB 取亮度。LA/RGBA 取亮度乘 Alpha，乘积全零时直接取 Alpha。 |
| `--occluder-feather`、`--clip-to-surface` / `--no-clip-to-surface` | 默认边界羽化 1.5 px，半径范围 0–512 px。作用于多边形、可见掩膜及启用的皮肤裁切。表面裁切默认关闭。 |
| `--mask-out`、`--crop-out` | render 可选输出。全图有效覆盖保存为 8 位 L，非零覆盖至少编码为 1。ROI 裁图保留原图的 RGB/RGBA 通道并与成图对应区域逐字节一致。 |

## 六、判读审计报告

- `decal_meta.ink_bbox` 为源贴花 Alpha 大于 8/255 的紧边框。各 mip 层的对称透明边界独立于贴花尺寸。`uv_mirror_error` 衡量该框内变形前的 Alpha 与其水平翻转的平均绝对差。
- `surface_info.roi_luma_median` 表示 ROI 的中位亮度，`highlight_reference_luma` 是实际用于高光衰减的亮度。皮肤检测像素数 ≤ 50 时，`skin_detected` 为 false，亮度统计取自 ROI。RGBA 的 `source-over` 仅使用原图 Alpha 大于零的像素检测皮肤和统计亮度。
- 透视可见性由曲面两个切向量的叉积法线与指向相机的单位向量决定。解析雅可比用于求逆、剔除折返和选择纹理 mip 层。画面内无正面投影时照常输出，`metrics.rendered_bbox` 为 null，`suggest` 给出定位提示。
- `metrics.rendered_bbox` 是非零有效覆盖的全图半开矩形。外部校验可比较 `original[mask == 0]` 与 `output[mask == 0]` 的全部通道。报告同时记录 `orig_mode`、`exif_orientation`、`has_icc_profile` 及三份文件的 SHA-256（render）。
- 退出码 0 表示成功。退出码 1 在 stdout 给出 `{"status":"error","error":"..."}`；退出码 2 给出姿态违规项。使用 `--help` 显示帮助文本。

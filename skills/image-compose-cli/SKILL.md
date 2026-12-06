---
name: image-compose-cli
description: Use when an AI Agent needs deterministic, Photoshop-free CLI image compositing and blending on illustrations or photos—including wrapping transparent PNG decals, logos, emblems, labels, or surface markings onto curved surfaces with accurate 3D elliptical-cylinder perspective, highlight-aware blending, explicit occlusion clipping, and byte-exact lossless preservation of untouched pixels.
---

# Image Compose CLI（非 PS 确定性融合与曲面贴图技能）

面向 AI Agent 直接用脚本操控的**纯确定性图像融合 CLI + Skill**，零重型 GUI 依赖（纯 `NumPy + Pillow`，无需 Photoshop、ImageMagick、GIMP 或 GPU 重绘）。核心原则：**只改动目标有效 Alpha 覆盖的像素，其余全画布逐像素 0 改动**；通过“2×2 四宫格诊断图 + 结构化 JSON 指标”支持 Agent 在 **1–3 轮内闭环调准**。

- **主 CLI 脚本**：[scripts/image_compose.py](scripts/image_compose.py)（安装后亦可使用 `image-compose` 命令）
- **详细参数与排错手册**：[references/decal-perspective-and-blending.md](references/decal-perspective-and-blending.md)

---

## 当前模块与扩展路线

| 模块（子命令） | 状态 | 适用任务 |
| --- | --- | --- |
| **`decal`（`preview` / `render`）** | **可用** | 将透明 PNG 贴花（瓶身/罐体 Logo、包装标签、衣面徽记/印花、皮肤纹样/贴纸）按 3D 椭圆柱透视包裹到目标曲面，叠加高光自适应融合与遮挡裁切 |
| **`through-cloth`**（规划中） | 待扩展 | 隔半透薄纱/织物透纹（确定性微散射柔化 + 织物暗部乘法 + 遮挡边界） |
| **`blend` / `color-match`**（规划中） | 待扩展 | 多图层确定性混合、色温/环境光匹配、局部高光与阴影迁移 |
| **`blender-decal`**（二期后端） | 待扩展 | 当姿态超出 2D 圆柱闸门（`|yaw|>35°`、深折痕挤压、大侧转扭曲）时，无头 Blender 渲染透明贴花通道再走同一套遮挡合成 |

---

## 硬规则与避坑边界（调用前必读）

1. **禁止对插画/二次元表面使用灰度置换或单目深度图做几何位移**：插画表面的明暗是色带、阴影与线稿而非真实几何高度，喂进位移场会把细线扯出台阶与锯齿。**明暗只进光影混合，不进几何位移。**
2. **禁止默认用自由薄板样条（TPS）或局部扩散重绘代替数学贴合**：裸像素锚点误差会毁掉对称图案；局部扩散重绘在小区域易产生像素漂移并洗平原始表面质感。
3. **预乘 Alpha + 4×4 超采样不可关闭**：变形前转预乘浮点并做超采样面积平均，是细线、尖角不泛黑/白边、不糊成墨点的底线。
4. **绝不对贴花本体做大半径羽化**：仅对显式遮挡边界（`--occluder` / `--visible-mask`）做约 `1.5 px` 微羽化；`render` 强制断言 `full_pixels_changed_outside_alpha == 0`。
5. **严守姿态闸门**：`decal` 仅覆盖正面至中度三分之四视角（`|yaw| ≤ 35°`、`|pitch| ≤ 25°`、`|roll| ≤ 30°`、无严重前折挤压）；超界返回 `pose_out_of_range`（退出码 `2`），不硬套 2D 变形。
6. **临时与试验输出统一落盘工作目录 `temp/<job>/`**：每轮均从同一张干净原图重算，绝不把已叠加草图喂回下一轮。
7. **维护通用性红线**：维护或扩展本 CLI + Skill 时，**严禁引入任何下游项目专属资源、图片素材、私有路径、特定角色/作品名称或业务特化描述**；所有新增子命令、参数与示例须保持领域中立通用，业务特化封装仅留在调用方仓库内。

---

## 标准 3 轮闭环工作流（`decal` 模块）

### 第 1 轮：给松 ROI 与初估姿态，生成四宫格诊断图

- **瓶子 / 包装 / 衣服 / 道具 Logo** 用 `--surface generic`（默认，按 ROI 中位亮度做自适应高光衰减，支持 `--ink multiply|softlight|normal|emissive`）；
- **人体皮肤 / 角色躯干曲面**用 `--surface skin`（自动估计皮肤区域、中位亮度、上部凹点锚定候选与下缘边界）。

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
1. 核对输出 JSON 中 `full_pixels_changed_outside_alpha == 0`、`uv_mirror_error`（对称素材应接近 `0`）与 `surface_coverage`；
2. 必须打开 100% 全分辨率成图与 `final_crop.png` 肉眼复核中轴对齐、远侧缩短、遮挡边界与细线清晰度。

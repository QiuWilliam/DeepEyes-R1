"""Pure PIL/OpenCV visual tools, Qwen2.5-VL smart_resize, coordinate back-projection, and IoU helpers.

Supports:
- `image_zoom_in_tool` (Phase 1 Baseline / DeepEyes v1 aligned)
- Phase 2 stateful multi-tool chaining: `image_zoom_in_tool`, `rotate_image`, `enhance_crop`
  (rotating updates the active working canvas so subsequent `zoom_in`/`enhance_crop`
  map coordinates pixel-accurately onto the rotated full-resolution image!)
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

try:
    import json_repair
except ImportError:
    json_repair = None


IMAGE_FACTOR = 28
DEFAULT_MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR          # 3,136
DEFAULT_MAX_PIXELS = 16384 * IMAGE_FACTOR * IMAGE_FACTOR      # 12,845,056 (Qwen2.5-VL & DeepEyes eval default)
DEFAULT_CROP_MAX_PIXELS = 2048 * IMAGE_FACTOR * IMAGE_FACTOR  # 1,605,632


def round_by_factor(number: float, factor: int = IMAGE_FACTOR) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int = IMAGE_FACTOR) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int = IMAGE_FACTOR) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[int, int]:
    """Qwen2.5-VL official smart_resize: takes (height, width) -> returns (new_height, new_width)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return int(h_bar), int(w_bar)


def compute_visual_tokens(width: int, height: int, factor: int = IMAGE_FACTOR) -> int:
    """Compute Qwen2.5-VL visual token count (patch_size=14, merge_size=2 => 28x28 per token)."""
    return max(1, (width // factor) * (height // factor))


def encode_pil_to_base64(image: Image.Image, fmt: str = "JPEG", quality: int = 92) -> Tuple[str, str]:
    """Encode PIL RGB image to base64 and return (mime_type, b64_str)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        image.save(buf, format="PNG")
        mime = "image/png"
    else:
        image.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    return mime, base64.b64encode(buf.getvalue()).decode("utf-8")


def compute_bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return float(inter_area / denom) if denom > 0 else 0.0


def compute_max_iou(pred_box: Sequence[float], gt_boxes: Sequence[Sequence[float]]) -> Optional[float]:
    if not gt_boxes:
        return None
    return max(compute_bbox_iou(pred_box, gt) for gt in gt_boxes)


def parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Safely extract and parse the last <tool_call>...</tool_call> JSON block (no eval)."""
    if not text or "<tool_call>" not in text:
        return None
    closed = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    raw = closed[-1].strip() if closed else text.split("<tool_call>")[-1].strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    if json_repair is not None:
        try:
            repaired = json_repair.loads(raw)
            if isinstance(repaired, dict):
                return repaired
        except Exception:
            pass
    return None


VALID_ROTATE_ANGLES = (90, 180, 270)
VALID_ENHANCE_MODES = ("clahe", "sharpen", "brighten")


def rotate_bbox_xyxy(box: Sequence[float], width: int, height: int, angle_cw: int) -> List[float]:
    """Transform an [x1, y1, x2, y2] bbox under clockwise rotation (0/90/180/270)."""
    ang = int(angle_cw) % 360
    x1, y1, x2, y2 = map(float, box)
    if ang == 0:
        return [x1, y1, x2, y2]
    if ang == 90:
        # (x, y) -> (H - y, x), new size = (H, W)
        nx1, nx2 = height - y2, height - y1
        ny1, ny2 = x1, x2
        return [nx1, ny1, nx2, ny2]
    if ang == 180:
        return [width - x2, height - y2, width - x1, height - y1]
    if ang == 270:
        # (x, y) -> (y, W - x), new size = (H, W)
        nx1, nx2 = y1, y2
        ny1, ny2 = width - x2, width - x1
        return [nx1, ny1, nx2, ny2]
    raise ValueError(f"Unsupported rotation angle: {angle_cw}")


def enhance_pil_image(region: Image.Image, mode: str = "clahe") -> Image.Image:
    """Apply lightweight CPU image enhancement (clahe / sharpen / brighten)."""
    region = region.convert("RGB")
    m = mode.lower().strip()
    arr = np.array(region)
    if m == "sharpen":
        # Unsharp-style boost + contrast stretch for blurry small text / objects
        blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=1.5)
        sharp = cv2.addWeighted(arr, 2.2, blurred, -1.2, 0)
        out = Image.fromarray(np.clip(sharp, 0, 255).astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(1.25)
        return out
    if m == "brighten":
        # Percentile-normalized gamma lift for severely dark / backlit scenes
        arr_f = arr.astype(np.float32) / 255.0
        hi = float(np.percentile(arr_f, 99.5))
        if hi > 0.02 and hi < 0.85:
            arr_f = np.clip(arr_f / hi, 0.0, 1.0)
        lifted = np.power(np.clip(arr_f, 1e-6, 1.0), 0.45)
        out = Image.fromarray(np.clip(lifted * 255.0, 0, 255).astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(1.12)
        return out
    if m == "clahe":
        # Auto-stretch + CLAHE on L-channel in LAB space (recovers hazy / low-contrast details)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        lo, hi = np.percentile(l_ch, [1.0, 99.0])
        if hi - lo > 2.0 and (hi - lo) < 200.0:
            l_stretched = np.clip((l_ch.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            l_stretched = l_ch
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_stretched)
        # Gently expand a/b chroma when severely washed out
        a_f = a_ch.astype(np.float32) - 128.0
        b_f = b_ch.astype(np.float32) - 128.0
        if np.std(a_f) < 6.0 and np.std(b_f) < 6.0:
            a_ch = np.clip(128.0 + a_f * 2.5, 0, 255).astype(np.uint8)
            b_ch = np.clip(128.0 + b_f * 2.5, 0, 255).astype(np.uint8)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))
    raise ValueError(f"mode must be one of {VALID_ENHANCE_MODES}, got {mode!r}")


@dataclass
class ToolExecutionResult:
    success: bool
    tool_name: str
    image: Optional[Image.Image] = None
    native_bbox: Optional[List[int]] = None  # [x1, y1, x2, y2] in active native image pixel coords
    input_bbox: Optional[List[float]] = None
    visual_tokens: int = 0
    rotation_deg: int = 0
    error: Optional[str] = None


class VisualToolExecutor:
    """Executes visual tools against native-resolution images with stateful multi-tool chaining.

    When `rotate_image` is called, the active working native image and model-seen input size are
    updated in place so subsequent `image_zoom_in_tool` or `enhance_crop` calls map coordinates
    pixel-accurately onto the rotated full-resolution image (supporting 2-hop Rotate -> Zoom/Enhance).
    """

    def __init__(
        self,
        ori_image: Image.Image,
        input_size: Tuple[int, int],
        allowed_tools: Optional[Sequence[str]] = None,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        crop_max_pixels: int = DEFAULT_CROP_MAX_PIXELS,
        rotate_max_pixels: Optional[int] = None,
        min_crop_edge: int = 28,
    ) -> None:
        self.ori_image = ori_image.convert("RGB")
        self.ori_width, self.ori_height = self.ori_image.size
        self.input_width, self.input_height = input_size
        # Stateful active workspace (starts equal to original image; updated on rotate_image)
        self.active_image = self.ori_image
        self.active_width, self.active_height = self.ori_width, self.ori_height
        self.active_input_width, self.active_input_height = self.input_width, self.input_height
        self.cumulative_rotation_deg: int = 0

        self.allowed_tools = set(allowed_tools or ["image_zoom_in_tool"])
        self.min_pixels = min_pixels
        self.crop_max_pixels = crop_max_pixels
        self.rotate_max_pixels = (
            int(rotate_max_pixels)
            if rotate_max_pixels is not None and int(rotate_max_pixels) > 0
            else max(self.crop_max_pixels, self.input_width * self.input_height)
        )
        self.min_crop_edge = min_crop_edge

    def _map_and_validate_bbox(self, bbox: Sequence[Any]) -> Tuple[List[int], List[float]]:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"bbox_2d must have 4 numbers, got: {bbox!r}")
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if any(math.isnan(v) or math.isinf(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"bbox_2d contains NaN/Inf: {bbox!r}")

        in_w, in_h = float(self.active_input_width), float(self.active_input_height)
        act_w, act_h = self.active_width, self.active_height

        # Clamp in active model-seen image space
        x1 = max(0.0, min(in_w, x1))
        y1 = max(0.0, min(in_h, y1))
        x2 = max(0.0, min(in_w, x2))
        y2 = max(0.0, min(in_h, y2))

        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"Degenerate bbox after clamp: {[x1, y1, x2, y2]}")

        # Map from active model-seen space back to active native high-resolution image space
        sx = act_w / in_w
        sy = act_h / in_h
        ox1 = int(math.floor(x1 * sx))
        oy1 = int(math.floor(y1 * sy))
        ox2 = int(math.ceil(x2 * sx))
        oy2 = int(math.ceil(y2 * sy))

        ox1 = max(0, min(act_w - 1, ox1))
        oy1 = max(0, min(act_h - 1, oy1))
        ox2 = max(ox1 + 1, min(act_w, ox2))
        oy2 = max(oy1 + 1, min(act_h, oy2))

        w = ox2 - ox1
        h = oy2 - oy1
        if max(w, h) / max(1, min(w, h)) > 100:
            raise ValueError(f"Extreme aspect ratio in bbox: {[ox1, oy1, ox2, oy2]}")

        # Gently pad tiny boxes to at least min_crop_edge (matching DeepEyes visual_toolbox_v2)
        if w < self.min_crop_edge or h < self.min_crop_edge:
            cx = (ox1 + ox2) / 2.0
            cy = (oy1 + oy2) / 2.0
            scale = self.min_crop_edge / float(min(w, h))
            half_w = math.ceil(w * scale * 0.5)
            half_h = math.ceil(h * scale * 0.5)
            ox1 = max(0, int(math.floor(cx - half_w)))
            oy1 = max(0, int(math.floor(cy - half_h)))
            ox2 = min(act_w, int(math.ceil(cx + half_w)))
            oy2 = min(act_h, int(math.ceil(cy + half_h)))
            if ox1 >= ox2 or oy1 >= oy2:
                raise ValueError(f"Invalid bbox after min-edge padding: {[ox1, oy1, ox2, oy2]}")

        return [ox1, oy1, ox2, oy2], [x1, y1, x2, y2]

    def _resize_output(self, img: Image.Image, max_pixels: Optional[int] = None) -> Tuple[Image.Image, int]:
        limit = self.crop_max_pixels if max_pixels is None else int(max_pixels)
        new_h, new_w = smart_resize(
            height=img.height,
            width=img.width,
            factor=IMAGE_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=limit,
        )
        if (new_w, new_h) != img.size:
            img = img.resize((new_w, new_h), resample=Image.BICUBIC)
        tokens = compute_visual_tokens(img.width, img.height)
        return img, tokens

    def execute(self, tool_call: Dict[str, Any]) -> ToolExecutionResult:
        tool_name = str(tool_call.get("name", "")).strip()
        args = tool_call.get("arguments") or {}
        if not isinstance(args, dict):
            return ToolExecutionResult(success=False, tool_name=tool_name, error="arguments must be a JSON object")

        if tool_name not in self.allowed_tools:
            return ToolExecutionResult(
                success=False,
                tool_name=tool_name,
                error=f"Tool {tool_name!r} is not enabled (allowed: {sorted(self.allowed_tools)})",
            )

        try:
            if tool_name in ("image_zoom_in_tool", "zoom_in"):
                bbox_raw = args.get("bbox_2d", args.get("bbox"))
                native_bbox, input_bbox = self._map_and_validate_bbox(bbox_raw)
                crop = self.active_image.crop(tuple(native_bbox))
                crop, tokens = self._resize_output(crop)
                return ToolExecutionResult(
                    success=True,
                    tool_name=tool_name,
                    image=crop,
                    native_bbox=native_bbox,
                    input_bbox=input_bbox,
                    visual_tokens=tokens,
                    rotation_deg=self.cumulative_rotation_deg,
                )

            if tool_name in ("image_rotate_tool", "rotate_image"):
                raw_angle = args.get("angle")
                if raw_angle is None:
                    raise ValueError("rotate_image requires 'angle' in {90, 180, 270}")
                angle_int = int(round(float(raw_angle))) % 360
                if angle_int not in VALID_ROTATE_ANGLES:
                    raise ValueError(f"angle must be 90, 180, or 270 (clockwise), got {raw_angle!r}")
                # Positive angle = clockwise (PIL.rotate uses counter-clockwise)
                rotated_native = self.active_image.rotate(-angle_int, expand=True)
                self.active_image = rotated_native
                self.active_width, self.active_height = rotated_native.size
                self.cumulative_rotation_deg = (self.cumulative_rotation_deg + angle_int) % 360

                rotated_out, tokens = self._resize_output(rotated_native, max_pixels=self.rotate_max_pixels)
                self.active_input_width, self.active_input_height = rotated_out.size
                return ToolExecutionResult(
                    success=True,
                    tool_name=tool_name,
                    image=rotated_out,
                    visual_tokens=tokens,
                    rotation_deg=self.cumulative_rotation_deg,
                )

            if tool_name == "enhance_crop":
                bbox_raw = args.get("bbox_2d", args.get("bbox"))
                mode = str(args.get("mode", "clahe")).lower().strip()
                if mode not in VALID_ENHANCE_MODES:
                    raise ValueError(f"mode must be one of {VALID_ENHANCE_MODES}, got {mode!r}")
                if bbox_raw is not None:
                    native_bbox, input_bbox = self._map_and_validate_bbox(bbox_raw)
                    region = self.active_image.crop(tuple(native_bbox))
                    region = enhance_pil_image(region, mode=mode)
                    region, tokens = self._resize_output(region, max_pixels=self.crop_max_pixels)
                else:
                    native_bbox, input_bbox = None, None
                    enhanced_native = enhance_pil_image(self.active_image, mode=mode)
                    # Update active workspace so follow-up zoom_in crops from the enhanced image!
                    self.active_image = enhanced_native
                    self.active_width, self.active_height = enhanced_native.size
                    region, tokens = self._resize_output(enhanced_native, max_pixels=self.rotate_max_pixels)
                    self.active_input_width, self.active_input_height = region.size
                return ToolExecutionResult(
                    success=True,
                    tool_name=tool_name,
                    image=region,
                    native_bbox=native_bbox,
                    input_bbox=input_bbox,
                    visual_tokens=tokens,
                    rotation_deg=self.cumulative_rotation_deg,
                )

            if tool_name == "draw_grid":
                grid_n = max(2, min(8, int(args.get("grid_size", 4))))
                vis = self.active_image.copy()
                vis, tokens = self._resize_output(vis, max_pixels=self.rotate_max_pixels)
                draw = ImageDraw.Draw(vis)
                w, h = vis.size
                for i in range(1, grid_n):
                    gx = int(round(w * i / grid_n))
                    gy = int(round(h * i / grid_n))
                    draw.line([(gx, 0), (gx, h)], fill=(255, 64, 64), width=2)
                    draw.line([(0, gy), (w, gy)], fill=(255, 64, 64), width=2)
                    draw.text((gx + 4, 4), f"x={gx}", fill=(255, 255, 0))
                    draw.text((4, gy + 4), f"y={gy}", fill=(255, 255, 0))
                return ToolExecutionResult(
                    success=True,
                    tool_name=tool_name,
                    image=vis,
                    visual_tokens=tokens,
                    rotation_deg=self.cumulative_rotation_deg,
                )

            return ToolExecutionResult(success=False, tool_name=tool_name, error=f"Unknown tool: {tool_name}")
        except Exception as exc:
            return ToolExecutionResult(
                success=False,
                tool_name=tool_name,
                error=f"{type(exc).__name__}: {exc}",
            )

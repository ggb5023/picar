#!/usr/bin/python3
#coding:utf8
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/simsun.ttc"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("/usr/share/fonts/chinese/simsun.ttc"),
    Path("/usr/share/fonts/truetype/arphic/ukai.ttc"),
    Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
)

# 专门用于渲染 ASCII（数字、英文、标点）的字体候选
ASCII_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
)

_CJK_FONT_AVAILABLE = False
_FALLBACK_FONT_USED = False


@lru_cache(maxsize=8)
def _load_font(size):
    global _CJK_FONT_AVAILABLE, _FALLBACK_FONT_USED
    # 优先查找中文字体
    for font_path in FONT_CANDIDATES[:11]:
        if font_path.exists():
            _CJK_FONT_AVAILABLE = True
            return ImageFont.truetype(str(font_path), size, encoding="utf-8")
    # 中文字体不可用，退而使用任何可用 TTF（保证数字、英文清晰可读）
    for font_path in FONT_CANDIDATES[11:]:
        if font_path.exists():
            _CJK_FONT_AVAILABLE = False
            _FALLBACK_FONT_USED = True
            return ImageFont.truetype(str(font_path), size, encoding="utf-8")
    _CJK_FONT_AVAILABLE = False
    _FALLBACK_FONT_USED = False
    return ImageFont.load_default()


@lru_cache(maxsize=8)
def _load_ascii_font(size):
    """加载专用的 ASCII 字体；某些 CJK 字体（如 wqy）可能不包含 ASCII。"""
    for font_path in ASCII_FONT_CANDIDATES:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size, encoding="utf-8")
    return None


def _measure_char(draw, ch, font):
    try:
        bbox = draw.textbbox((0, 0), ch, font=font)
        return bbox[2] - bbox[0]
    except AttributeError:
        return draw.textsize(ch, font=font)[0]


def cv2ImgAddText(image, text, x, y, textColor=(0, 255, 0), textSize=20):
    cjk_font = _load_font(textSize)
    ascii_font = _load_ascii_font(textSize) or cjk_font
    image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    # 逐字渲染：CJK 字符用 cjk_font，ASCII 字符用 ascii_font，避免字体字符集缺失
    cur_x = x
    for ch in text:
        font = cjk_font if ord(ch) >= 0x80 else ascii_font
        draw.text((cur_x, y), ch, textColor, font=font)
        cur_x += _measure_char(draw, ch, font)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

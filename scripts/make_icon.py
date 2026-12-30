"""生成 quack-fg 应用图标：assets/icon.ico（多尺寸）、icon_1024.png / icon_256.png 与 icon_256.rgba（CPUI 窗口图标）。

图标含义：一只向右的橡皮鸭（quack）+ 身后两道青色残影（被插入的中间帧），代表实时帧生成。

运行：python scripts/make_icon.py
依赖：Pillow
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

S = 1024
MARGIN = 24
RADIUS = 232

TEAL = (79, 209, 201)
NIGHT_TOP = (24, 38, 66)
NIGHT_BOTTOM = (6, 12, 26)


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def vertical_gradient(size, top_color, bottom_color, y0, y1):
    """竖直渐变 RGBA 图层：y0 处为 top_color，y1 处为 bottom_color。"""
    w, h = size
    img = Image.new("RGBA", size)
    px = img.load()
    for y in range(h):
        t = (y - y0) / max(1, (y1 - y0))
        t = min(1.0, max(0.0, t))
        color = lerp(top_color, bottom_color, t) + (255,)
        for x in range(w):
            px[x, y] = color
    return img


def tile_mask():
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (MARGIN, MARGIN, S - MARGIN, S - MARGIN), radius=RADIUS, fill=255
    )
    return mask


def make_background():
    """深蓝圆角方块 + 顶部琥珀色柔光 + 细边框。"""
    grad = vertical_gradient((S, S), NIGHT_TOP, NIGHT_BOTTOM, 0, S)
    mask = tile_mask()

    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((150, -320, 900, 360), fill=(255, 186, 64, 76))
    glow = glow.filter(ImageFilter.GaussianBlur(150))

    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)
    img.alpha_composite(Image.composite(glow, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))

    border = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle(
        (MARGIN, MARGIN, S - MARGIN, S - MARGIN),
        radius=RADIUS,
        outline=(150, 185, 235, 70),
        width=7,
    )
    img.alpha_composite(border)
    return img


def duck_silhouette(with_beak=True):
    """橡皮鸭侧影（头 + 颈 + 身 + 尾 [+ 喙]）的 L 掩膜。"""
    sil = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(sil)
    # 尾巴（向左上翘起）
    d.polygon([(232, 668), (276, 468), (420, 520)], fill=255)
    # 身体
    d.ellipse((225, 468, 735, 812), fill=255)
    # 脖子（连接头与身体）
    d.ellipse((452, 392, 706, 628), fill=255)
    # 头
    d.ellipse((498, 256, 782, 540), fill=255)
    if with_beak:
        # 喙
        d.ellipse((863, 410, 947, 494), fill=255)
        d.polygon([(742, 386), (905, 412), (905, 492), (742, 492)], fill=255)
    return sil


def build_duck():
    """带渐变、翅膀、喙与眼睛的彩色橡皮鸭（RGBA）。"""
    sil = duck_silhouette()

    # 身体 + 头的竖直渐变：亮黄 → 琥珀
    body_grad = vertical_gradient((S, S), (255, 224, 102), (245, 160, 26), 250, 815)
    duck = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    duck.paste(body_grad, (0, 0), sil)

    # 头顶高光
    hl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(hl).ellipse((540, 280, 690, 380), fill=(255, 248, 214, 90))
    hl = hl.filter(ImageFilter.GaussianBlur(26))
    duck.alpha_composite(Image.composite(hl, Image.new("RGBA", (S, S), (0, 0, 0, 0)), sil))

    # 翅膀：身体中左部一块稍深的琥珀色椭圆
    wing = Image.new("RGBA", (260, 164), (0, 0, 0, 0))
    ImageDraw.Draw(wing).ellipse((4, 4, 256, 160), fill=(233, 150, 26, 200))
    wing = wing.rotate(14, resample=Image.BICUBIC, expand=True)
    wx, wy = 420 - wing.width // 2, 660 - wing.height // 2
    duck.alpha_composite(wing, (wx, wy))

    # 喙：橙红渐变（单独掩膜）
    beak_mask = Image.new("L", (S, S), 0)
    bd = ImageDraw.Draw(beak_mask)
    bd.ellipse((863, 410, 947, 494), fill=255)
    bd.polygon([(742, 388), (905, 412), (905, 492), (742, 492)], fill=255)
    beak_grad = vertical_gradient((S, S), (255, 183, 66), (255, 122, 26), 386, 494)
    beak = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    beak.paste(beak_grad, (0, 0), beak_mask)
    # 上下喙之间的一条分缝
    gap = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(gap).line((766, 462, 922, 462), fill=(176, 74, 12, 150), width=9)
    gap = Image.composite(gap, Image.new("RGBA", (S, S), (0, 0, 0, 0)), beak_mask)
    beak.alpha_composite(gap)
    duck.alpha_composite(beak)

    # 眼睛 + 高光
    eye = ImageDraw.Draw(duck)
    eye.ellipse((654, 330, 718, 394), fill=(13, 23, 43, 255))
    eye.ellipse((680, 341, 700, 361), fill=(255, 255, 255, 235))
    return duck, sil


def build_mark():
    """残影（插入的中间帧）→ 阴影 → 主鸭，最后裁进圆角方块。"""
    duck, sil = build_duck()

    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # 两道青色残影：向左后方错开的半透明鸭影（不含喙），表示被插入的中间帧
    echo = duck_silhouette(with_beak=False)
    bbox = echo.getbbox()
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    crop = echo.crop(bbox)
    for scale, dx, alpha in ((0.80, -186, 0.15), (0.90, -96, 0.30)):
        w = int(crop.width * scale)
        h = int(crop.height * scale)
        ghost = crop.resize((w, h), Image.LANCZOS)
        ghost = ghost.point(lambda v, a=alpha: int(v * a))
        tint = Image.new("RGBA", (w, h), TEAL + (255,))
        tint.putalpha(ghost)
        layer.alpha_composite(tint, (int(cx + dx - w / 2), int(cy + 6 - h / 2)))

    # 主鸭脚下的柔和阴影
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse((250, 776, 760, 856), fill=(0, 0, 0, 130))
    shadow = shadow.filter(ImageFilter.GaussianBlur(26))
    layer.alpha_composite(shadow)

    layer.alpha_composite(duck)

    # 统一裁进圆角方块
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(layer, (0, 0), tile_mask())
    return out


def main():
    icon = make_background()
    mark = build_mark()
    # 叠加（不是 paste，保留背景的圆角透明）
    icon.alpha_composite(mark)
    icon.save(ASSETS / "icon_1024.png")

    # 多尺寸 ico（Windows 资源管理器 / exe 图标）
    sizes = [16, 24, 32, 48, 64, 128, 256]
    base = icon.resize((256, 256), Image.LANCZOS)
    base.save(ASSETS / "icon.ico", format="ICO", sizes=[(s, s) for s in sizes])
    base.save(ASSETS / "icon_256.png")

    # CPUI 窗口图标：256x256 原始 RGBA 字节（与 CPUI Bitmap::from_rgba 对应）
    rgba = base.convert("RGBA").tobytes()
    (ASSETS / "icon_256.rgba").write_bytes(rgba)
    assert len(rgba) == 256 * 256 * 4
    print("icon written:", (ASSETS / "icon.ico").stat().st_size, "bytes ico,", len(rgba), "bytes rgba")


if __name__ == "__main__":
    main()
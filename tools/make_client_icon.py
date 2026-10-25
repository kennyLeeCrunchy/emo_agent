# 一次性脚本：把前端 brand-mark（渐变圆角方块 + HeartHandshake）渲染成 client 的 icon.ico
from pathlib import Path

import resvg_py
from PIL import Image
import io

SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#8b5cf6"/>
      <stop offset="1" stop-color="#d946ef"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="256" height="256" rx="81" fill="url(#g)"/>
  <g transform="translate(70,70) scale(4.8333)" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>
    <path d="M12 5 9.04 7.96a2.17 2.17 0 0 0 0 3.08c.82.82 2.13.85 3 .07l2.07-1.9a2.82 2.82 0 0 1 3.79 0l2.96 2.66"/>
    <path d="m18 15-2-2"/>
    <path d="m15 18-2-2"/>
  </g>
</svg>
"""

png_bytes = resvg_py.svg_to_bytes(SVG, width=256, height=256)
img = Image.open(io.BytesIO(bytes(png_bytes))).convert("RGBA")
out = Path(__file__).resolve().parents[1] / "client/src-tauri/icons/icon.ico"
out.parent.mkdir(parents=True, exist_ok=True)
img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
img.save(out.parent / "icon-preview.png")
print(f"written {out}")

# Cuts the owner's Alan picture (1024 x 1536 PNG with transparency) into animation layers:
#   body (with the head top and the forearm removed and the coat filled in behind them),
#   head (above a soft neckline), cuff (sleeve end) and hand.
# Run: python3 cut_layers.py alan.png   -> layers.json (data URIs and positions) used by alan_photo.svg.html
# Joint pivots in picture pixels: neck 528,192 · elbow 390,548 · wrist 345,500.
# Face marks used by the overlay: left eye 513,101 · right eye 567,114 · lip line 510,152 to 548,162.
import sys, io, json, base64
import numpy as np, cv2
from PIL import Image

im = np.array(Image.open(sys.argv[1]).convert("RGBA")); H, W = im.shape[:2]

# hand: skin pixels inside the box around the open palm
x0, y0, x1, y1 = 232, 394, 374, 528
box = im[y0:y1, x0:x1].astype(int); R, G, B, A = box[..., 0], box[..., 1], box[..., 2], box[..., 3]
hm = np.zeros((H, W), np.uint8); hm[y0:y1, x0:x1] = ((A > 40) & (R > 95) & (R > B + 8) & (R >= G)).astype(np.uint8) * 255
hm = cv2.dilate(cv2.morphologyEx(hm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), np.ones((5, 5), np.uint8))
# cuff: an ellipse around the sleeve end, minus the hand
cm = np.zeros((H, W), np.uint8); cv2.ellipse(cm, (336, 522), (62, 56), -20, 0, 360, 255, -1)
cm = ((cm > 0) & (im[..., 3] > 10) & (hm == 0)).astype(np.uint8) * 255
fm = np.maximum(hm, cm)
hand = im.copy(); hand[..., 3] = np.where(hm > 0, im[..., 3], 0)
cuff = im.copy(); cuff[..., 3] = np.where(cm > 0, im[..., 3], 0)
# body: fill the coat in where the forearm was
cover = cv2.dilate(fm, np.ones((7, 7), np.uint8))
rgb = cv2.inpaint(np.ascontiguousarray(im[..., :3]), cover, 11, cv2.INPAINT_TELEA)
al = cv2.inpaint(np.ascontiguousarray(im[..., 3]), cover, 11, cv2.INPAINT_TELEA)
body = im.copy(); body[..., :3] = np.where(cover[..., None] > 0, rgb, im[..., :3]); body[..., 3] = np.where(cover > 0, np.where(al > 140, 255, 0), im[..., 3])
# head: everything above a curved neckline, feathered over 8 px
yy, xx = np.mgrid[0:H, 0:W]; neck = 172 + ((xx - 528) / 60.0) ** 2 * 6
fade = np.clip((neck - yy) / 8.0, 0, 1); fade[(xx <= 420) | (xx >= 650)] = 0
head = im.copy(); head[..., 3] = (im[..., 3] * fade).astype(np.uint8)
body[..., 3] = np.where((yy < neck) & (xx > 420) & (xx < 650) & (yy < 150), 0, body[..., 3]).astype(np.uint8)

out = {}
for name, a in [("body", body), ("head", head), ("cuff", cuff), ("hand", hand)]:
    I = Image.fromarray(a); bb = I.getbbox(); I = I.crop(bb); buf = io.BytesIO(); I.save(buf, "WEBP", quality=88, method=6)
    out[name] = {"x": bb[0], "y": bb[1], "w": bb[2] - bb[0], "h": bb[3] - bb[1], "src": "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()}
json.dump(out, open("layers.json", "w")); print({k: (v["x"], v["y"], v["w"], v["h"]) for k, v in out.items()})

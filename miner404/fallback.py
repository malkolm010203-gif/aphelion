from __future__ import annotations

import io
import json
import math

import numpy as np
from PIL import Image, ImageFilter

TEMPLATE = """export default function generate(THREE) {
  const material = new THREE.MeshStandardMaterial({ color: 0x%s, roughness: 0.6, metalness: 0.0 });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.5, 48, 32), material);
  mesh.scale.setScalar(0.95);
  const root = new THREE.Group();
  root.add(mesh);
  return root;
}
"""


def dominant_color(image: bytes) -> str:
    pixels = Image.open(io.BytesIO(image)).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    center = np.asarray(pixels, dtype=np.uint8)[16:48, 16:48].reshape(-1, 3)
    red, green, blue = (int(v) for v in np.median(center, axis=0))
    return f"{red:02x}{green:02x}{blue:02x}"


VOLUME = """export default function generate(THREE) {
  const cores = CORES;
  const side = 208, cells = side * side;
  const field = new Float32Array(cells).fill(-48);
  const shade = new Float32Array(cells * 3);
  const c = new THREE.Color();
  for (const [cx,cy,radius,paint] of cores) {
    c.setHex(paint);
    const x = 2*cx+9, y = 2*cy+9, r = radius/50, span = Math.ceil(r+3);
    for (let j = Math.max(0,y-span); j <= Math.min(side-1,y+span); j++) {
      const h = r*r - (y-j)*(y-j);
      for (let i = Math.max(0,x-span); i <= Math.min(side-1,x+span); i++) {
        const s = j*side+i;
        const f = h - (x-i)*(x-i);
        if (f <= field[s]) continue;
        field[s] = f;
        shade[s*3] = c.r;
        shade[s*3+1] = c.g;
        shade[s*3+2] = c.b;
      }
    }
  }
  const level = new Float32Array(cells);
  for (let j=1; j<side-1; j++) for (let i=1; i<side-1; i++) {
    const k = j*side+i;
    let u = (8*field[k]+field[k-1]+field[k+1]+field[k-side]+field[k+side])/12;
    level[k] = u > 0 ? Math.max(.1,u) : Math.min(-.1,u);
  }
  const adj=[-1,1,-side,side];
  const smoothed=new Float32Array(cells);
  const tones=new Float32Array(cells*3);
  for(let k=0;k<10;k++) {
    for(let i=side+1;i<cells-side-1;i++) {
      if(level[i]<=0) continue;
      let sum=0, weight=0, r=0, g=0, b=0;
      for(const step of adj) {
        const j=i+step;
        sum+=level[j];
        if(level[j]<=0) continue;
        r+=shade[3*j];
        g+=shade[3*j+1];
        b+=shade[3*j+2];
        weight++;
      }
      smoothed[i]=Math.max(.1,.35*level[i]+.65*(1+.25*sum));
      const norm=1/(weight+2);
      tones[3*i]=(r+2*shade[3*i])*norm;
      tones[3*i+1]=(g+2*shade[3*i+1])*norm;
      tones[3*i+2]=(b+2*shade[3*i+2])*norm;
    }
    for(let i=0;i<cells;i++) if(level[i]>0) level[i]=smoothed[i];
    shade.set(tones);
  }
  const points=[], colors=[], indices=[], seam=new Map();
  const pos=new Int32Array(cells).fill(-1);
  function point(i) {
    if (pos[i]>=0) return pos[i];
    const x=i%side, y=Math.floor(i/side), z=Math.sqrt(level[i]);
    pos[i]=points.length/3;
    points.push(x,y,z,x,y,-z);
    for(let j=0;j<2;j++) colors.push(shade[3*i],shade[3*i+1],shade[3*i+2]);
    return pos[i];
  }
  function rim(i,j) {
    const key=i*cells+j;
    if(seam.has(key)) return seam.get(key);
    const t=Math.max(.04,Math.min(.96,level[i]/(level[i]-level[j])));
    const a=i%side, b=Math.floor(i/side);
    const index=points.length/3;
    points.push(a+(j%side-a)*t,b+(Math.floor(j/side)-b)*t,0);
    colors.push(shade[3*i],shade[3*i+1],shade[3*i+2]);
    seam.set(key,index);
    return index;
  }
  function face(a,b,d) {
    if(level[a]<=0) {
      if(level[b]>0) face(b,d,a);
      else if(level[d]>0) face(d,a,b);
      return;
    }
    const x=point(a);
    if(level[b]>0 && level[d]>0) {
      const y=point(b), z=point(d);
      indices.push(x,y,z,x+1,z+1,y+1);
    } else if(level[b]<=0 && level[d]<=0) {
      const y=rim(a,b), z=rim(a,d);
      indices.push(x,y,z,x+1,z,y);
    } else if(level[b]>0) {
      const y=point(b), u=rim(b,d), v=rim(a,d);
      indices.push(x,y,u,x,u,v,x+1,u,y+1,x+1,v,u);
    } else face(d,a,b);
  }
  for(let j=1; j<side-2; j++) for(let i=1; i<side-2; i++) {
    const a=j*side+i,b=a+1,d=b+side,e=a+side;
    if(level[a]<=0 && level[b]<=0 && level[d]<=0 && level[e]<=0) continue;
    if(level[a]+level[d]>=level[b]+level[e]) {
      face(a,b,d);
      face(a,d,e);
    } else {
      face(a,b,e);
      face(b,d,e);
    }
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.Float32BufferAttribute(points,3));
  g.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  g.setIndex(indices);
  g.computeVertexNormals();
  g.center();
  g.computeBoundingBox();
  const size=g.boundingBox.getSize(new THREE.Vector3());
  const scale=.98/Math.max(size.x,size.y,size.z);
  const model=new THREE.Mesh(g,new THREE.MeshStandardMaterial({vertexColors:true,roughness:.58,metalness:.03}));
  model.scale.setScalar(scale);
  const root=new THREE.Group();
  root.add(model);
  return root;
}
"""


def _parts(body: np.ndarray) -> list[list[tuple[int, int]]]:
    mask = np.pad(body, 1)
    groups = []
    for i, j in zip(*np.nonzero(mask)):
        if not mask[i, j]:
            continue
        points = [(int(i), int(j))]
        mask[i, j] = False
        for y, x in points:
            for yy, xx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if mask[yy, xx]:
                    points.append((yy, xx))
                    mask[yy, xx] = False
        groups.append(points)
    return groups


def _shape(image: bytes) -> list[list[int]]:
    with Image.open(io.BytesIO(image)) as im:
        if im.width * im.height > 16777216 or min(im.size) < 48:
            return []
        rgb = im.convert("RGB")
    rgb.thumbnail((192, 192), Image.Resampling.BOX)
    z = np.asarray(rgb, dtype=np.int32)
    h, w, _ = z.shape
    if min(h, w) < 20:
        return []
    left = np.median(z[:, :4], axis=1).astype(np.int32)
    right = np.median(z[:, -4:], axis=1).astype(np.int32)
    if np.count_nonzero(np.max(abs(left - right), axis=1) > 60) * 3 > h:
        return []
    ramp = np.arange(w, dtype=np.int32)[None, :, None]
    diff = z - (left[:, None] * (w - 1 - ramp) + right[:, None] * ramp) // (w - 1)
    diff = np.abs(diff).max(axis=2) + np.ptp(diff, axis=2) // 2
    border = np.concatenate((diff[0], diff[-1], diff[:, 0], diff[:, -1]))
    limit = max(15, min(46, int(np.percentile(border, 90)) + 9))
    fg = Image.fromarray((diff > limit).astype(np.uint8) * 255)
    fg = fg.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    mask = np.pad(np.asarray(fg) > 0, 1)
    boundary = mask[1:-1, 1:-1]
    if not 0.015 * w * h < boundary.sum() < 0.87 * w * h:
        return []
    biggest = max(_parts(boundary), key=len, default=[])
    if len(biggest) < max(120, w*h//60):
        return []
    ys, xs = np.asarray(biggest).T - 1
    if np.count_nonzero((ys == 0) | (xs == 0) | (ys == h-1) | (xs == w-1)) > (w+h)//4:
        return []
    cut = np.zeros((h, w), dtype=np.uint8)
    cut[ys, xs] = 255
    box = Image.fromarray(cut).getbbox()
    cropped = Image.fromarray(cut).crop(box)
    if min(cropped.size) < 6:
        return []
    dims = tuple(max(1, v * 96 // max(cropped.size)) for v in cropped.size)
    body = np.asarray(cropped.resize(dims, Image.Resampling.BOX))[::-1] > 96
    color = np.asarray(rgb.crop(box).resize(dims, Image.Resampling.BOX))[::-1]
    hh, ww = body.shape
    if min(hh, ww) < 4 or body.sum() < 120:
        return []
    region = np.pad(np.uint8(body)*255, 2)
    profile = Image.fromarray(region).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    body = np.asarray(profile)[2:-2, 2:-2] > 0
    part = max(_parts(body), key=len, default=[])
    if len(part) < 120:
        return []
    body = np.zeros((hh, ww), dtype=bool)
    py, px = np.asarray(part).T - 1
    body[py, px] = True
    for hole in _parts(~body):
        if len(hole) > max(15, len(part)//32):
            continue
        if any(a in (1,hh) or b in (1,ww) for a,b in hole):
            continue
        py, px = np.asarray(hole).T - 1
        body[py, px] = True
    pad = np.pad(body, 1)
    def distance(a):
        axis = np.arange(a.shape[1], dtype=np.int32)
        squared = (axis[None, :] - axis[:, None]) ** 2
        return np.min(a[:, None, :] + squared[None], axis=2)
    dist = distance(distance(np.int32(pad)*50000).T).T[1:-1, 1:-1]
    if dist.max() < 5:
        return []
    y, x = np.indices(body.shape)
    valid = body.copy()
    result = []
    for index in np.argsort(-dist.ravel(), kind="stable"):
        j, i = divmod(int(index), ww)
        if not valid[j, i]:
            continue
        radius = max(1.14, math.sqrt(int(dist[j, i])) - 0.28)
        d = (x-i)**2 + (y-j)**2
        valid[d <= max(0, min((radius-1.01)**2,(0.36*radius)**2))] = False
        palette = color[(d <= max(1, (0.55*radius)**2)) & body]
        r, g, b = (int(q) for q in np.median(palette, axis=0))
        result.append([i, j, round(radius*100), (r<<16) + (g<<8) + b])
    return result


def fallback_module(image: bytes) -> str:
    try:
        cores = _shape(image)
        if cores:
            return VOLUME.replace("CORES", json.dumps(cores, separators=(",", ":")))
    except (OSError, ValueError, TypeError, ArithmeticError, IndexError):
        pass
    return TEMPLATE % dominant_color(image)

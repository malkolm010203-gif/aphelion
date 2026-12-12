from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import random
import re
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Unpack, cast

from PIL import Image
from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from . import patch, photo, prompts, texcost, tilt
from .codefix import fix_module, restore_argument
from .powfix import fix_unary_pow
from .budget import (CALL_LIMIT, CREDIT_LIMIT, HARD_ROOM, LOW_BUDGET, PRICING, RESERVE_OUTPUT, SAFETY, Budget, call_credits,
                     exact_case, worst_case)
from .fallback import fallback_module
from .images import data_url, object_closeup, png_data_url, to_jpeg, view_sheet, zoomed_views
from .stretch import stretches_by_edits, stretches_whole_object

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6-astra"
SELECT_EFFORT = "medium"
GATE_EFFORT = "high"
GATE_MAX_OUTPUT = 16384
GENERATE_MAX_OUTPUT = 32768
SELECT_MAX_OUTPUT = 8192
GARBAGE_PENALTY = 2.0
ASTRA_MAX_OUTPUT = 22000
EFFORT_MAX_OUTPUT = {"xhigh": 44000, "max": 64000}
WALL_CAP = 42000
WALL_RESEND_OFFSET = 7000
GRID_WEIGHT = 0.25
PARENT_MARGIN = 0.25
JOIN_ATTEMPTS = 6
RENDER_WAITS = (5, 10, 20, 40, 60, 60)
RENDER_TIMEOUT_RETRIES = 2
RENDER_THROTTLE_RETRIES = 60
RRA_GIVE_UPS = 4
CHAIN_ROOM = 24
OPTIONAL_ROOM = 12
DRAFT_ID = 1
REDRAFT_ID = 50
RESCUE_DRAFT_ID = 80
REWRITE_BASE = 100
REPAIR_OFFSET = 5000
SELECT_ID = 9000
FINAL_SELECT_ID = 9800
TEXT_READ_ID = 9985
TEXT_CHECK_ID = 9984
CHECK_ID = 9950
CRITIQUE_ID = 9400
JUDGE_DRAW = 0.7
CHECK_SEVERITY = 5
GATE_ANGLES = ("slightly left of the front", "slightly right of the front")
TAIL_MAX_OUTPUT = 20000
TAIL_ASK_MAX_OUTPUT = 2000
TAIL_KEEP_CALLS = 2
VERTEX_LIMIT = 250000
VERTEX_GOAL = 240000
VERTEX_EFFORT = "high"
SPEED_REPAIR_ID = 9770
SPEED_HINTS = 4
SPEED_FALLBACKS = 24
GATE_LOW_MAX_OUTPUT = 4096
SIZED_EXTRA = {"high": 8000, "xhigh": 20000, "max": 30000}
PATCH_HELD = {"high": 9000, "xhigh": 26000, "max": 26000}
LATE_STEPS = (16, 15, 14, 13, 12, 11, 10, 9, 8)
MID_STEPS = (7, 6, 5, 4)
EARLY_STEPS = (3, 2, 1)
ASTRA_STEPS = (6, 4, 1)
LOW_ROUND_COST = {("gpt-6.2-sol", "max"): (14600, 9125)}

ASTRA62 = "gpt-6.2-astra"
P12_EFFORT = "high"
P12_STEP = 11
P12_MAX_OUTPUT = 6000
P12_ASK_MAX_OUTPUT = 1500
P12_ROOM = 5000
P12_CHARS_PER_TOKEN = 2.5
P12_TOKENS_PER_IMAGE = 1500

FRONT_JUDGE = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff",
                            lighting="neutral")
GRID_VIEW = RenderOptions(lighting="neutral")

WRAPPER = """
function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) mesh.parent.remove(mesh);
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
}

function __vertices404(root) {
  let count = 0;
  root.traverse(function (node) {
    if ((node.isMesh || node.isLine || node.isPoints) && node.geometry && node.geometry.attributes && node.geometry.attributes.position) {
      count += node.geometry.attributes.position.count;
    }
  });
  return count;
}

function __like404(array, size) {
  return array instanceof Float32Array ? new Float32Array(size)
    : array instanceof Uint16Array ? new Uint16Array(size)
    : array instanceof Uint32Array ? new Uint32Array(size)
    : array instanceof Uint8Array ? new Uint8Array(size)
    : array instanceof Int8Array ? new Int8Array(size)
    : array instanceof Int16Array ? new Int16Array(size)
    : array instanceof Int32Array ? new Int32Array(size)
    : array instanceof Uint8ClampedArray ? new Uint8ClampedArray(size)
    : array instanceof Float64Array ? new Float64Array(size) : null;
}

function __weld404(THREE, root) {
  const bits = new Float32Array(1);
  const word = new Uint32Array(bits.buffer);
  const done = new Set();
  root.traverse(function (node) {
    if (!(node.isMesh || node.isLine || node.isPoints)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes || !geometry.attributes.position || done.has(geometry)) return;
    done.add(geometry);
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const count = geometry.attributes.position.count;
    const parts = [];
    for (const name of Object.keys(geometry.attributes)) {
      const attribute = geometry.attributes[name];
      const shared = attribute.isInterleavedBufferAttribute ? attribute.data : null;
      const array = shared ? shared.array : attribute.array;
      const size = attribute.itemSize;
      if (attribute.count !== count || !__like404(array, 0) || !(size >= 1)) return;
      parts.push({ name: name, attribute: attribute, array: array, size: size,
        stride: shared ? shared.stride : size, offset: shared ? attribute.offset : 0 });
    }
    const old = geometry.index ? geometry.index.array : null;
    const length = old ? geometry.index.count : count;
    if (old) for (let j = 0; j < length; j++) if (!(old[j] < count)) return;
    let capacity = 16;
    while (capacity < count * 2) capacity *= 2;
    const mask = capacity - 1;
    const table = new Int32Array(capacity).fill(-1);
    const keep = new Uint32Array(count);
    const remap = new Uint32Array(count);
    let unique = 0;
    for (let i = 0; i < count; i++) {
      let h = 0x2545f491;
      for (const part of parts) {
        const base = i * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) {
          bits[0] = part.array[base + k] + 0;
          h = Math.imul(h ^ word[0], 0x9e3779b1);
          h ^= h >>> 15;
        }
      }
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h ^= h >>> 13;
      let slot = h & mask;
      for (;;) {
        const found = table[slot];
        if (found < 0) {
          table[slot] = unique;
          keep[unique] = i;
          remap[i] = unique;
          unique += 1;
          break;
        }
        const first = keep[found];
        let same = true;
        for (const part of parts) {
          const a = first * part.stride + part.offset;
          const b = i * part.stride + part.offset;
          for (let k = 0; k < part.size && same; k++) same = part.array[a + k] === part.array[b + k];
          if (!same) break;
        }
        if (same) { remap[i] = found; break; }
        slot = (slot + 1) & mask;
      }
    }
    if (unique === count) return;
    for (const part of parts) {
      const out = __like404(part.array, unique * part.size);
      for (let j = 0; j < unique; j++) {
        const from = keep[j] * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) out[j * part.size + k] = part.array[from + k];
      }
      geometry.setAttribute(part.name, new THREE.BufferAttribute(out, part.size, part.attribute.normalized));
    }
    const index = unique > 65535 ? new Uint32Array(length) : new Uint16Array(length);
    for (let j = 0; j < length; j++) index[j] = remap[old ? old[j] : j];
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
  });
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  const found = __textures404(root);
  const textures = [...found.keys()];
  const bytes = t => t.image.data.byteLength;
  if (textures.reduce((s, t) => s + bytes(t), 0) <= limit) return;
  textures.sort((a, b) => bytes(a) - bytes(b));
  const linear = new Float64Array(256);
  const gamma = new Uint8Array(65536);
  for (let i = 0; i < 256; i++) {
    const v = i / 255;
    linear[i] = v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4;
  }
  for (let i = 0; i < gamma.length; i++) {
    const v = i / 65535;
    gamma[i] = Math.round(255 * (v <= .0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - .055));
  }
  for (let n = 0; n < textures.length; n++) {
    const t = textures[n];
    const {width: w, height: h, data} = t.image;
    const c = data.length / (w * h);
    const budget = Math.floor(limit / (textures.length - n));
    if (bytes(t) <= budget || !Number.isInteger(c) || c < 1 || c > 4) {
      limit -= bytes(t);
      continue;
    }
    const count = Math.max(1, Math.floor(budget * w * h / bytes(t)));
    const u = Math.max(1, Math.min(w, count, Math.round(Math.sqrt(count * w / h))));
    const v = Math.max(1, Math.min(h, Math.floor(count / u)));
    const out = data.slice(0, u * v * c);
    const color = t.colorSpace === THREE.SRGBColorSpace && c >= 3 && data instanceof Uint8Array;
    const fp = data instanceof Float32Array;
    const alpha = color && c === 4 && found.get(t).every(([m, key]) => key === "map" && (m.transparent || m.alphaTest > 0 || m.alphaHash));
    const packed = t.type === THREE.HalfFloatType || (c === 1 && t.format === THREE.RGBAFormat);
    const acc = new Float64Array(4);
    const area = w * h;
    for (let y = 0; y < v; y++) {
      const y0 = y * h, y1 = y0 + h;
      for (let x = 0; x < u; x++) {
        const x0 = x * w, x1 = x0 + w;
        const p = (y * u + x) * c;
        if (packed) {
          const i = (Math.floor((y0 + h * .5) / v) * w + Math.floor((x0 + w * .5) / u)) * c;
          for (let k = 0; k < c; k++) out[p + k] = data[i + k];
          continue;
        }
        acc.fill(0);
        let sum = 0;
        for (let j = Math.floor(y0 / v); j * v < y1; j++) {
          const dy = Math.min(y1, (j + 1) * v) - Math.max(y0, j * v);
          for (let i = Math.floor(x0 / u); i * u < x1; i++) {
            const a = dy * (Math.min(x1, (i + 1) * u) - Math.max(x0, i * u));
            const b = (j * w + i) * c;
            if (color) {
              const f = alpha ? a * data[b + 3] : a;
              sum += f;
              for (let k = 0; k < 3; k++) acc[k] += f * linear[data[b + k]];
              if (c === 4) acc[3] += a * data[b + 3];
            } else {
              for (let k = 0; k < c; k++) acc[k] += a * data[b + k];
            }
          }
        }
        for (let k = 0; k < c; k++) {
          if (color && k < 3) out[p + k] = sum ? gamma[Math.round(65535 * acc[k] / sum)] : 0;
          else out[p + k] = fp ? acc[k] / area : Math.round(acc[k] / area);
        }
      }
    }
    const next = new THREE.DataTexture(out, u, v, t.format, t.type);
    for (const key of ['wrapS','wrapT','magFilter','minFilter','generateMipmaps','colorSpace','flipY','anisotropy',
        'rotation','matrixAutoUpdate','channel','mapping','premultiplyAlpha','internalFormat']) next[key] = t[key];
    next.repeat.copy(t.repeat);
    next.offset.copy(t.offset);
    next.center.copy(t.center);
    next.matrix.copy(t.matrix);
    next.needsUpdate = true;
    for (const [material, key] of found.get(t)) material[key] = next;
    limit -= out.byteLength;
  }
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__asset404(THREE));
  if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);
  if (__vertices404(root) > 250000) __weld404(THREE, root);
  __shrinkTextures404(THREE, root, 4194304);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = 0.95 / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
"""
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"


_EXPORT_LINE = "export default function generate(THREE) {\n"
_OUTLINE_FUNCTION = """
function __bake404(THREE, root) {
  root.updateMatrixWorld(true);
  let vertices = 0;
  root.traverse(function (node) {
    if (node.geometry && node.geometry.attributes.position && !node.isInstancedMesh) vertices += node.geometry.attributes.position.count;
  });
  if (vertices > 250000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    places.set(node, place);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (node.matrixWorld.determinant() < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && node.matrixWorld.determinant() < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
  });
  root.updateMatrixWorld(true);
}
"""
_BAKE_RESET = "    node.scale.set(1, 1, 1);\n  });\n  root.updateMatrixWorld(true);\n}\n"
_BAKE_RESET_FIXED = "    node.scale.set(1, 1, 1);\n    node.updateMatrix();\n  });\n  root.updateMatrixWorld(true);\n}\n"


def chain_wrapper(fill: float, outline_fit: bool = False) -> str:
    wrapper = WRAPPER.replace("0.95 / extent", f"{fill} / extent", 1)
    if outline_fit:
        bake = _OUTLINE_FUNCTION.replace(_BAKE_RESET, _BAKE_RESET_FIXED, 1)
        wrapper = wrapper.replace(_FIT, "  __bake404(THREE, root);\n" + _FIT, 1).replace(_EXPORT_LINE, bake + "\n" + _EXPORT_LINE, 1)
    return wrapper


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")


_WS_ARG = r"([^,()]+(?:\([^()]*\))?[^,()]*)"


def _nonuniform_scales(raw: str) -> int:
    n = 0
    for m in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw or ""):
        n += len({x.strip() for x in m.group(1, 2, 3)}) > 1
    n += len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw or ""))
    return n


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


def _render_limit(response: Any) -> bool:
    if getattr(response, "status_code", None) != 429:
        return False
    try:
        raw = response.content
        return isinstance(raw, bytes) and len(raw) <= 4096 and json.loads(raw).get("error") == "render_limit_exhausted"
    except (AttributeError, TypeError, ValueError, RuntimeError, RecursionError):
        return False


class PatientRenderer:
    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self.gateway_codes: tuple[int, ...] = (500, 502, 504)
        self.cap = 0
        self.room = 0
        self.rendered: set[str] = set()
        self.divided: set[str] = set()
        self.refused = 0
        self.give_ups = 0

    def render(self, source: str, options: RenderOptions, room: int = 0) -> bytes:
        return self._counted(source, options, room)

    def over(self, room: int) -> bool:
        return self.cap > 0 and len(self.rendered) >= self.cap - room

    @contextmanager
    def reserving(self, room: int) -> Iterator[None]:
        saved = self.room
        self.room = max(saved, room)
        try:
            yield
        finally:
            self.room = saved

    def _counted(self, source: str, options: RenderOptions, room: int) -> bytes:
        def key(view: RenderOptions) -> str:
            return hashlib.sha256(json.dumps([view.query(), source], sort_keys=True).encode()).hexdigest()

        reserve = max(room, self.room)
        full = key(options)
        if full not in self.divided:
            if full not in self.rendered and self.over(reserve):
                self.refused += 1
                raise _render_capped()
            try:
                image = self._patient(source, options)
            except RenderRejected as rejection:
                if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                    raise
                self.divided.add(full)
            else:
                self.rendered.add(full)
                return image
        views = [replace(options, thetas=(t,), phis=(p,)) for t, p in zip(options.thetas, options.phis, strict=True)]
        missing = {key(view) for view in views} - self.rendered
        if missing and self.over(reserve + len(missing) - 1):
            self.refused += 1
            raise _render_capped()
        images: dict[str, bytes] = {}
        tiles = []
        for view in views:
            part = key(view)
            if part not in images:
                images[part] = self._patient(source, view)
                self.rendered.add(part)
            tiles.append(images[part])
        return grid_of(tiles, options)

    def _give_up(self, error: Exception) -> RenderRejected:
        if self.give_ups >= RRA_GIVE_UPS:
            if isinstance(error, RenderUnavailable):
                raise error
            raise RenderUnavailable(f"Renderer request failed: {error}") from error
        self.give_ups += 1
        return _render_timeout()

    def _patient(self, source: str, options: RenderOptions) -> bytes:
        waits = iter(RENDER_WAITS)
        timeouts = 0
        throttled = 0
        busy = 2
        while True:
            try:
                return self._renderer.render(source, options)
            except RenderRejected:
                raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                if _render_limit(response):
                    raise
                if getattr(response, "status_code", None) in self.gateway_codes:
                    timeouts += 1
                    if timeouts > RENDER_TIMEOUT_RETRIES:
                        raise self._give_up(error) from error
                if getattr(response, "status_code", None) in (429, 503):
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    if getattr(response, "status_code", None) is None:
                        raise self._give_up(error) from error
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except Exception as error:
                response = getattr(error, "response", None)
                if _render_limit(response):
                    raise RenderUnavailable(f"Renderer request failed: {error}") from error
                status = getattr(response, "status_code", None)
                if status in (429, 503):
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise RenderUnavailable(f"Renderer request failed: {error}") from error
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in self.gateway_codes:
                    raise
                timeouts += 1
                if timeouts > RENDER_TIMEOUT_RETRIES:
                    raise self._give_up(error) from error
                time.sleep(next(waits, 60))


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


OVERLOAD_WAITS = (5, 15, 30, 60)
OVERLOADED = ("Unusable provider response", "currently overloaded", "server_is_overloaded", "HTTP 429")
CREDENTIAL_SIGNS = ("credential", "subscription")


def retryable(error: APIError) -> bool:
    cause = error.__cause__
    if isinstance(cause, ExchangePending):
        return False
    if isinstance(cause, WitnessError) and cause.source == "gateway":
        return cause.code == "capture_failed"
    status = getattr(error, "status_code", None)
    if status is not None and status != 429:
        return status in (408, 500, 502, 503, 504)
    if error.code:
        return error.code in ("server_error", "server_is_overloaded", "rate_limit_exceeded", "temporarily_unavailable",
                              "stream_disconnected")
    if isinstance(cause, json.JSONDecodeError):
        return cause.pos == len(cause.doc) and cause.doc.lstrip().startswith("{")
    if isinstance(cause, ValueError) and str(cause) == "Missing completed OpenAI response":
        return True
    if isinstance(cause, WitnessError) and cause.source == "provider" and cause.status_code == 200:
        if cause.param or cause.provider_code:
            return False
        message = (cause.provider_message or "").casefold()
        if message.endswith(("malformed stream", "stream disconnected before completion",
                             "connection closed before response completed")):
            return True
    return status == 429 or any(sign in str(error) for sign in OVERLOADED)


class CallFailed(Exception):
    pass


@dataclass
class Candidate:
    name: str
    source: str
    front: bytes
    sides: bytes
    raw: str = ""
    views: list[bytes] = field(default_factory=list)
    parent: Candidate | None = None
    fixes: list[str] = field(default_factory=list)
    notes: str = ""
    shots: list[bytes] = field(default_factory=list)


@dataclass
class Judgement:
    score: float
    fixes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Draft:
    start: str
    model: str
    effort: str


@dataclass(frozen=True)
class Step:
    rewrites: tuple[tuple[str, str], ...] = ()
    focus: tuple[str, ...] = ()
    fallback: tuple[str, str] | None = None
    patch: bool = False
    info: tuple[str, ...] = ()
    nudge: str = ""
    gate_views: int = 2


@dataclass(frozen=True)
class StagePlan:
    drafts: tuple[Draft, ...]
    steps: tuple[Step, ...]
    draft_keep: int = 0
    fill: float = 0.99
    keep_dark: bool = False
    merge_call: tuple[str, str] = (SOL, "high")
    merge_others: int = 2
    merge_rounds: int = 1
    render_cap: int = 0
    tail: tuple[Step, ...] = ()


@dataclass
class Call:
    request_id: int
    model: str
    instructions: str
    content: list[dict[str, Any]]
    effort: str
    max_output_tokens: int
    text: dict[str, Any] | None = None
    estimate: float = 0.0
    reserve_output: int = 0
    hard: bool = False
    asks: tuple[float, ...] = ()


def sized_output(model: str, effort: str, patch_edit: bool, parent_tokens: float, cap: int) -> int:
    standard = RESERVE_OUTPUT.get((model, cap), cap)
    if model != SOL or effort not in SIZED_EXTRA:
        return standard
    return min(standard, PATCH_HELD[effort] if patch_edit else int(parent_tokens) + SIZED_EXTRA[effort])


def extract_source(text: str) -> str | None:
    text = text.strip()
    blocks = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", text) if _EXPORT.search(b)]
    if blocks:
        text = blocks[-1].strip()
    return text if _EXPORT.search(text) else None


_EXP_OPERAND = r"(?:\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]\n]*\])*(?:\([^()\n]*\))?|\([^()\n]*\))"
_UNARY_POW = re.compile(r"-\s*(" + _EXP_OPERAND + r")\s*\*\*\s*(-?\s*" + _EXP_OPERAND + r")")
_PREFIX_WORDS = ("return", "typeof", "case", "yield", "void", "in", "of", "else", "do")


def exponent_safe(source: str) -> str:
    out, last = [], 0
    for m in _UNARY_POW.finditer(source):
        before = source[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        word = re.search(r"[A-Za-z_$][\w$]*$", before)
        if prev and (prev.isalnum() or prev in "_$)]}\"'`") and not (word and word.group(0) in _PREFIX_WORDS):
            continue
        out += [source[last:m.start()], f"-({m.group(1)} ** {m.group(2)})"]
        last = m.end()
    return "".join(out) + source[last:] if out else source

def pow_safe(source: str) -> str:
    source = exponent_safe(source)
    try:
        return fix_unary_pow(source)
    except Exception:
        return source


def normalize(source: str, wrapper: str = WRAPPER) -> str:
    source = pow_safe(source)
    match = _EXPORT.search(source)
    if match is None:
        return source
    inner = source[: match.start()] + "function __asset404(" + source[match.end():]
    return inner + "\n" + wrapper


_DECIMATE = """function __reduce404(THREE, root) {
  let need = __vertices404(root) - 242000;
  if (need <= 8000 || need > 458000) return;
  root.updateMatrixWorld(true);
  const size = new THREE.Box3().setFromObject(root).getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  const tasks = [];
  let room = 0;
  root.traverse(function (mesh) {
    if (!mesh.isMesh || mesh.isInstancedMesh || mesh.isSkinnedMesh || !mesh.visible) return;
    const g = mesh.geometry, p = g.attributes.position;
    if (!p || p.count < 1024 || p.itemSize !== 3 || !g.index || g.index.count % 3) return;
    if (g.drawRange.start || g.drawRange.count < g.index.count || Object.keys(g.morphAttributes).length) return;
    const attrs = Object.keys(g.attributes);
    if (attrs.some(k => {
      const a = g.attributes[k];
      return a.isInterleavedBufferAttribute || a.isInstancedBufferAttribute || a.count !== p.count || !__like404(a.array, 0);
    })) return;
    if (p.normalized || p.isFloat16BufferAttribute || !g.attributes.normal) return;
    if (attrs.some(k => !(g.attributes[k].array instanceof Float32Array))) return;
    const groups = g.groups;
    let off = 0;
    for (const part of groups) {
      if (part.start !== off || part.count % 3) return;
      off += part.count;
    }
    if (groups.length && off !== g.index.count) return;
    const limit = extent / mesh.matrixWorld.getMaxScaleOnAxis();
    if (!(limit > 0 && Number.isFinite(limit))) return;
    tasks.push({mesh, g, attrs, limit});
    room += p.count;
  });
  if (room * .8 < need) return;
  tasks.sort((a,b) => b.g.attributes.position.count - a.g.attributes.position.count);
  for (const item of tasks) {
    if (need <= 0) break;
    const {mesh, g, attrs, limit} = item;
    const p = g.attributes.position.array, n = g.attributes.position.count;
    const want = Math.min(Math.floor(n * .8), Math.ceil(n * need / room));
    room -= n;
    const x = new Uint32Array(g.index.array), num = x.length;
    const flags = new Uint8Array(n), locked = new Uint8Array(n);
    const link = new Int32Array(num), head = new Int32Array(n);
    const star = new Int32Array(n), counts = new Int32Array(n);
    const to = new Int32Array(n), adjacent = new Int32Array(80);
    const mat = new Int32Array(n).fill(-1);
    for (const group of g.groups) {
      const id = group.materialIndex;
      for (let i = group.start; i < group.start + group.count; i++) {
        const v = x[i];
        if (mat[v] !== -1 && mat[v] !== id) flags[v] = 1;
        mat[v] = id;
      }
    }
    for (let i=0; i<n; i++) to[i] = i;
    let removed = 0;
    const step = i => i % 3 === 2 ? i-2 : i+1;
    const prev = i => i % 3 === 0 ? i+2 : i-1;
    for (let pass = 0; pass < 10 && removed < want; pass++) {
      const before = removed;
      head.fill(-1);
      locked.fill(0);
      star.fill(-1);
      for (let i=0; i<num; i+=3) {
        const a = to[x[i]], b = to[x[i+1]], c = to[x[i+2]];
        x[i]=a; x[i+1]=b; x[i+2]=c;
        if (a===b || b===c || a===c) continue;
        link[i]=head[a]; head[a]=i;
        link[i+1]=head[b]; head[b]=i+1;
        link[i+2]=head[c]; head[c]=i+2;
      }
      const eps = limit * Math.min(.00045, .00006 * (1 + pass * pass));
      for (let v=0; v<n && removed < want; v++) {
        if (locked[v] || flags[v] || head[v]<0) continue;
        let degree=0, ok=true;
        for (let i=head[v]; i>=0; i=link[i]) {
          const u=x[step(i)];
          if (degree>=adjacent.length || star[u]===v) {ok=false;break;}
          adjacent[degree++]=u;
          star[u]=v;
          counts[u]=0;
        }
        if (!ok || degree<3) continue;
        for (let i=head[v]; i>=0; i=link[i]) {
          const u=x[prev(i)];
          if (star[u]!==v || ++counts[u]!==1) {ok=false;break;}
        }
        if (!ok) {flags[v]=1;continue;}
        const a=3*v, px=p[a], py=p[a+1], pz=p[a+2];
        let w=-1, shortest=limit*limit*.0004;
        for (let k=0; k<degree; k++) {
          const u=adjacent[k];
          if (locked[u] || flags[u]) continue;
          const b=3*u, dx=p[b]-px,dy=p[b+1]-py,dz=p[b+2]-pz;
          const d=dx*dx+dy*dy+dz*dz;
          if (d>0 && d<shortest) {shortest=d;w=u;}
        }
        if (w<0) continue;
        let common=0, fan=0;
        for (let i=head[w]; i>=0; i=link[i]) {
          fan++;
          if (star[x[step(i)]]===v) common++;
        }
        if (common!==2 || fan+degree<7 || fan>80) continue;
        const dx=p[3*w]-px,dy=p[3*w+1]-py,dz=p[3*w+2]-pz;
        for (let i=head[v]; i>=0; i=link[i]) {
          const j=x[step(i)], k=x[prev(i)];
          if (j===w || k===w) continue;
          const b=3*j,c=3*k;
          const ux=p[b]-px,uy=p[b+1]-py,uz=p[b+2]-pz;
          const vx=p[c]-px,vy=p[c+1]-py,vz=p[c+2]-pz;
          const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
          const ax=nx+dy*(uz-vz)-dz*(uy-vy);
          const ay=ny+dz*(ux-vx)-dx*(uz-vz);
          const az=nz+dx*(uy-vy)-dy*(ux-vx);
          const dot=ax*nx+ay*ny+az*nz, area=nx*nx+ny*ny+nz*nz, gap=nx*dx+ny*dy+nz*dz;
          if (!(dot>area*.08 && dot*dot>.96*area*(ax*ax+ay*ay+az*az) && gap*gap<=eps*eps*area)) {ok=false;break;}
        }
        if (!ok) continue;
        to[v]=w;
        removed++;
        locked[v]=1;
        for (let u=0; u<degree; u++) locked[adjacent[u]]=1;
      }
      if (removed===before && pass>=3) break;
    }
    if (!removed) continue;
    const out = new THREE.BufferGeometry();
    let index=0;
    for (let v=0; v<n; v++) if (to[v]===v) head[v]=index++;
    for (const key of attrs) {
      const attr=g.attributes[key], d=attr.itemSize;
      const buf=__like404(attr.array,index*d);
      let j=0;
      for (let v=0; v<n; v++) if (to[v]===v) {
        for (let m=0; m<d; m++) buf[j++]=attr.array[v*d+m];
      }
      out.setAttribute(key,new THREE.BufferAttribute(buf,d,attr.normalized));
    }
    let length=0;
    const resolve = v => {
      while (to[v]!==v) v=to[v];
      return head[v];
    };
    for (const group of g.groups.length ? g.groups : [{start:0,count:num}]) {
      const start=length;
      for (let i=group.start; i<group.start+group.count; i+=3) {
        const a=resolve(x[i]),b=resolve(x[i+1]),c=resolve(x[i+2]);
        if (a===b || a===c || b===c) continue;
        x[length++]=a; x[length++]=b; x[length++]=c;
      }
      if (g.groups.length) out.addGroup(start,length-start,group.materialIndex);
    }
    out.setIndex(new THREE.BufferAttribute(x.slice(0,length),1));
    mesh.geometry=out;
    need-=removed;
  }
}
"""


_GROUP = """function __group404(THREE, root) {
  root.updateMatrixWorld(true);
  const parents = new Map(), groups = [];
  let left = 50000, work = 12000000;
  function sameArray(a, b) {
    if (a === b) return true;
    if (!a || !b || a.itemSize !== b.itemSize || a.normalized !== b.normalized || a.gpuType !== b.gpuType) return false;
    const x = a.array, y = b.array;
    if (!x || !y || x.length !== y.length) return false;
    if (!((x instanceof Float32Array && y instanceof Float32Array) || (x instanceof Uint16Array && y instanceof Uint16Array) || (x instanceof Uint32Array && y instanceof Uint32Array) || (x instanceof Uint8Array && y instanceof Uint8Array))) return false;
    work -= x.length;
    if (work < 0) return false;
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
    return true;
  }
  function sameGeometry(g, h) {
    if (g === h) return true;
    if (g.drawRange.start !== h.drawRange.start || g.drawRange.count !== h.drawRange.count) return false;
    if (Object.keys(g.attributes).length !== Object.keys(h.attributes).length || !sameArray(g.index, h.index)) return false;
    for (const k of Object.keys(g.attributes)) if (!sameArray(g.attributes[k], h.attributes[k])) return false;
    return true;
  }
  function sameSurface(a, b) {
    if (a === b) return true;
    if (a.type !== b.type || a.onBeforeCompile !== b.onBeforeCompile || a.customProgramCacheKey !== b.customProgramCacheKey) return false;
    const keys = Object.keys(a);
    if (keys.length !== Object.keys(b).length) return false;
    for (const k of keys) {
      if (k === 'uuid' || k === 'name' || k === 'color' || k === 'userData') continue;
      const x = a[k], y = b[k];
      if (x === y) continue;
      if ((k === 'defines' || k === 'iridescenceThicknessRange') && x && y &&
          Object.keys(x).length === Object.keys(y).length && Object.keys(x).every(s => x[s] === y[s])) continue;
      if (x && y && (x.isColor || x.isVector2 || x.isVector3 || x.isEuler) && x.equals(y)) continue;
      return false;
    }
    return true;
  }
  const x = new THREE.Vector3(), y = new THREE.Vector3(), z = new THREE.Vector3();
  root.traverse(function (o) {
    if (o.isInstancedMesh) { left -= o.count; return; }
    if (work < 0 || !o.isMesh || o.isSkinnedMesh || o.isBatchedMesh || !o.visible || o.children.length || !o.parent) return;
    const g = o.geometry, m = o.material;
    if (!m || !m.isMeshStandardMaterial || !m.visible || m.transparent || m.transmission || m.alphaHash || !m.depthWrite) return;
    if (!g || !g.attributes.position || g.isInstancedBufferGeometry || Object.keys(g.morphAttributes).length) return;
    if (Object.values(g.attributes).some(a => a.isInterleavedBufferAttribute || a.isInstancedBufferAttribute)) return;
    if (!(o.matrix.determinant() > 0) || !(o.matrixWorld.determinant() > 0)) return;
    o.matrixWorld.extractBasis(x, y, z);
    x.normalize(); y.normalize(); z.normalize();
    if (Math.max(Math.abs(x.dot(y)), Math.abs(x.dot(z)), Math.abs(y.dot(z))) > 0.000001) return;
    if (!parents.has(o.parent)) parents.set(o.parent, new Map());
    const bins = parents.get(o.parent);
    const key = [g.attributes.position.count, g.index ? g.index.count : 0, m.type, o.renderOrder, o.layers.mask, o.castShadow, o.receiveShadow, o.frustumCulled].join(':');
    if (!bins.has(key)) bins.set(key, []);
    const bin = bins.get(key);
    for (const group of bin) {
      if ((work -= 100) < 0) return;
      const first = group[0];
      if (sameSurface(m, first.material) && sameGeometry(g, first.geometry)) { group.push(o); return; }
    }
    const group = [o];
    bin.push(group);
    groups.push(group);
  });
  let draws = __drawCalls404(root), vertices = __vertices404(root);
  groups.sort((a, b) => b.length - a.length);
  let last = 0;
  for (const group of groups) {
    if (draws <= 200 && vertices <= 250000 && group.length !== last) break;
    if (group.length < 2 || group.length > left) continue;
    const a = group[0], parent = a.parent, m = a.material;
    const colors = group.some(o => !m.color.equals(o.material.color));
    const material = colors ? m.clone() : m;
    if (colors) material.color.setRGB(1, 1, 1);
    const mesh = new THREE.InstancedMesh(a.geometry, material, group.length);
    mesh.layers.mask = a.layers.mask;
    mesh.renderOrder = a.renderOrder;
    mesh.castShadow = a.castShadow;
    mesh.receiveShadow = a.receiveShadow;
    mesh.frustumCulled = a.frustumCulled;
    for (let i = 0; i < group.length; i++) {
      mesh.setMatrixAt(i, group[i].matrix);
      if (colors) mesh.setColorAt(i, group[i].material.color);
      parent.remove(group[i]);
    }
    parent.add(mesh);
    left -= group.length;
    last = group.length;
    draws -= group.length - 1;
    vertices -= (group.length - 1) * a.geometry.attributes.position.count;
  }
}
"""


class Pipeline:
    def __init__(self, image: bytes, seed: int, calls: ModelCalls, renderer: Renderer) -> None:
        self.image = image
        self.seed = seed
        self.history: list[tuple[int, str, bool]] = []
        self.changes: list[tuple[int, str, bool]] = []
        self.calls = calls
        self.renderer = PatientRenderer(renderer)
        self.budget = Budget()
        self.target = {"type": "input_image", "image_url": png_data_url(image), "detail": "high"}
        self.digest = hashlib.sha256(image).hexdigest()
        self.best_so_far: str | None = None
        self.wrapper = WRAPPER
        self.closeup: list[dict[str, Any]] = []
        self.instructions = prompts.GENERATE_CHAIN
        self.slant_routed = False
        try:
            if photo.slanted_long_object(image):
                self.instructions = prompts.GENERATE_CHAIN_SLANT
                self.slant_routed = True
        except Exception:
            pass
        self.astra_cap = ASTRA_MAX_OUTPUT
        self.patch_ratios: list[float] = []
        self.end_reserve = 0.0
        self.gate_notes = ""
        self.cut = False
        self.p12_done = False
        self.plan = StagePlan(drafts=(), steps=())
        self.salt = 0
        self.capped: set[int] = set()
        self.reduced: set[str] = set()
        self.grouped: set[str] = set()
        self.alternates: list[tuple[str, str]] = []

    def wrap(self, raw: str, wrapper: str | None = None) -> str:
        wrapper = self.wrapper if wrapper is None else wrapper
        if raw in self.grouped:
            wrapper = wrapper.replace("function __drawCalls404(root) {", _GROUP + "\nfunction __drawCalls404(root) {", 1)
            wrapper = wrapper.replace("if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);", "__group404(THREE, root);", 1)
        if raw in self.reduced:
            step = "  __shrinkTextures404(THREE, root, 4194304);"
            wrapper = wrapper.replace("function __drawCalls404(root) {", _DECIMATE + "\nfunction __drawCalls404(root) {", 1)
            wrapper = wrapper.replace(step, "  __reduce404(THREE, root);\n" + step, 1)
        return normalize(raw, wrapper)

    def compact(self, name: str, raw: str, errors: str) -> Candidate | None:
        count = vertex_count(errors)
        grouped = groupable(errors)
        if not grouped and not VERTEX_LIMIT < count <= 700000:
            return None
        if raw in self.reduced or raw in self.grouped or self.renderer.over(CHAIN_ROOM + 2):
            return None
        chosen = self.grouped if grouped else self.reduced
        chosen.add(raw)
        kept = False
        try:
            source = self.wrap(raw)
            if len(source.encode()) > 1040000:
                return None
            result = self.render_module(name, source, raw)
            if isinstance(result, Candidate):
                kept = True
                return result
            return None
        finally:
            if not kept:
                chosen.discard(raw)

    def merge_call(self, request_id: int, parent: Candidate, child: Candidate) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return self.module_call(request_id, SOL, "high", [
            {"type": "input_text", "text": "CURRENT version: close-ups from the judge's four front cameras (30 degrees left, 30 degrees right, from slightly below, from above), then its grid:"},
            *[image(v) for v in parent.views], image(parent.sides),
            {"type": "input_text", "text": "NEW version (its latest rewrite): the same views:"},
            *[image(v) for v in child.views], image(child.sides),
            {"type": "input_text", "text": prompts.MERGE_ROUND.format(current=parent.raw, new=child.raw)}])

    def checked(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not winner.raw or not winner.views:
            return winner
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in winner.views]
        call = Call(CHECK_ID, SOL, prompts.CHECK_SYSTEM, [self.target, *views, {"type": "input_text", "text": prompts.CHECK_USER}],
                    SELECT_EFFORT, SELECT_MAX_OUTPUT, text=prompts.check_schema())
        reply = self.run_stage(pool, [call])[0]
        try:
            found = json.loads(reply.output_text) if reply is not None else {}
            faults, severity = [str(f) for f in found.get("faults", [])][:6], int(found.get("severity", 0))
        except (ValueError, TypeError, AttributeError):
            return winner
        if not faults or severity < CHECK_SEVERITY:
            return winner
        note = prompts.CHECK_NOTE.format(faults="\n".join(f"- {fault}" for fault in faults))
        child = self.modules(pool, [self.rewrite_call(CHECK_ID + 10, SOL, "high", winner, "", note)], ["checked"])[0]
        if child is None:
            return winner
        return self.select(pool, [child, winner], {winner.name}, 1, CHECK_ID + 20)[0]

    def merged_pick(self, pool: ThreadPoolExecutor, drafts: list[Candidate], picked: Candidate, offset: int = 0) -> Candidate:
        if len(drafts) < 2:
            return picked
        labels = [chr(65 + i) for i in range(len(drafts))]
        by = dict(zip(labels, drafts, strict=True))
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for label, draft in by.items():
            content += [{"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"}, image(draft.front),
                        {"type": "input_text", "text": f"CANDIDATE {label} GRID:"}, image(draft.sides)]
        content.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        reply = self.run_stage(pool, [Call(CRITIQUE_ID + offset, SOL, prompts.CRITIQUE_SYSTEM, content, "high", 16384,
                                           text=prompts.critique_schema(labels))])[0]
        try:
            critique = json.loads(reply.output_text) if reply is not None else None
            notes = {entry["label"]: entry for entry in critique["candidates"] if entry.get("label") in by}
            base = critique["base"] if critique.get("base") in by else labels[drafts.index(picked)]
        except (ValueError, TypeError, KeyError, AttributeError):
            return picked
        others = sorted((label for label in labels if label != base),
                        key=lambda label: -len(notes.get(label, {}).get("strengths", [])))[:self.plan.merge_others]
        notes.update(self.draft_notes_each(pool, by, [base, *others], offset))

        def block(label: str, role: str) -> str:
            note = notes.get(label, {})
            return (f"{role} MODULE (candidate {label})\nStrengths: " + "; ".join(note.get("strengths", [])) + "\nWeaknesses: "
                    + "; ".join(note.get("weaknesses", [])) + f"\n```javascript\n{by[label].raw}\n```")

        text = prompts.MERGE_PICK + "\n\n" + block(base, "BASE") + "".join("\n\n" + block(label, "OTHER") for label in others)
        model, effort = self.plan.merge_call
        cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        views: list[dict[str, Any]] = []
        for label, role in ((base, "BASE"), *((label, "OTHER") for label in others)):
            views += [{"type": "input_text", "text": f"{role} MODULE (candidate {label}) FRONT VIEWS:"}, image(by[label].front),
                      {"type": "input_text", "text": f"{role} MODULE (candidate {label}) GRID:"}, image(by[label].sides)]
        call = Call(CRITIQUE_ID + 10 + offset, model, self.instructions,
                    [{"type": "input_text", "text": text}, self.target, *self.closeup, *views], effort, cap)
        merged = self.modules(pool, [call], ["dm" if not offset else f"dm{offset // 20 + 1}"])[0]
        return merged if merged is not None else picked

    def fit_rest(self, base: list[Step], index: int, module: Candidate) -> list[Step]:
        if LOW_BUDGET:
            return self.fit_rest_low(base, index, module)
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        judge = worst_case(SOL, 4000, 9, SELECT_MAX_OUTPUT)

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = ROUND_COST.get((model, effort), ROUND_COST[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))


        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
                if spent + worst_case(model, text, 7, cap) > usable:
                    return False
                spent += rewrite_cost(step)
                if spent + 2 * judge > usable:
                    return False
                spent += 2 * SELECT_CALL_CREDITS
            return True

        xhigh = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0] == (SOL, "xhigh")]
        astra = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0][0] == ASTRA]
        lowered = len(xhigh) // 2
        moves = ([("high", i) for i in xhigh[:lowered]]
                 + [("xhigh", i) for i in astra] + [("high", i) for i in xhigh[lowered:]])
        for kind, i in moves:
            if fits():
                break
            rest[i] = replace(rest[i], rewrites=((SOL, kind),))
        return rest

    def fit_rest_low(self, base: Sequence[Step], index: int, module: Candidate) -> Sequence[Step]:
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        ceiling = CREDIT_LIMIT * (1 - HARD_ROOM)
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        costs = {**ROUND_COST, **LOW_ROUND_COST}
        asks_by_views = {views: self.gate_reserve(views) for views in {step.gate_views for step in rest}}

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = costs.get((model, effort), costs[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))

        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
                asks = sum(asks_by_views[step.gate_views])
                held = exact_case(model, text, 7, sized_output(model, effort, step.patch, size, cap))
                if spent + held + asks > usable or spent + exact_case(model, text, 7, cap) > ceiling:
                    return False
                spent += rewrite_cost(step)
                if spent + asks > usable:
                    return False
                spent += step.gate_views * SELECT_CALL_CREDITS
            return True

        at = lambda steps: [k - index for k in steps if index <= k < index + len(rest)]
        moves = ([("high", i) for i in at(LATE_STEPS)] + [("xhigh", i) for i in at(ASTRA_STEPS) if rest[i].rewrites[:1]
                  and rest[i].rewrites[0][0] == ASTRA] + [("drop", i) for i in at(LATE_STEPS) if i]
                 + [("xhigh", i) for i in at(MID_STEPS)] + [("high", i) for i in at(MID_STEPS)]
                 + [("drop", i) for i in at(MID_STEPS) if i]
                 + [("xhigh", i) for i in at(EARLY_STEPS)] + [("high", i) for i in at(EARLY_STEPS)])
        for kind, i in moves:
            if fits():
                break
            if not rest[i].rewrites:
                continue
            now = rest[i].rewrites[0]
            if kind == "drop":
                rest[i] = replace(rest[i], rewrites=())
            elif kind == "xhigh" and (now[0] == ASTRA or now == (SOL, "max")):
                rest[i] = replace(rest[i], rewrites=((SOL, "xhigh"),), fallback=(SOL, "high"))
            elif kind == "high" and now in ((SOL, "xhigh"), (SOL, "max")) or kind == "high" and now[0] == ASTRA:
                rest[i] = replace(rest[i], rewrites=((SOL, "high"),), fallback=None)
        return rest

    def draft_notes_each(self, pool: ThreadPoolExecutor, by: dict[str, Candidate], chosen: list[str], offset: int) -> dict[str, dict]:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        calls = [Call(CRITIQUE_ID + offset + 1 + k, SOL, prompts.DRAFT_NOTES_SYSTEM,
                      [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup,
                       {"type": "input_text", "text": "CANDIDATE FRONT VIEWS:"}, image(by[label].front),
                       {"type": "input_text", "text": "CANDIDATE GRID:"}, image(by[label].sides),
                       {"type": "input_text", "text": prompts.DRAFT_NOTES_USER}],
                      "medium", SELECT_MAX_OUTPUT, text=prompts.DRAFT_NOTES_SCHEMA)
                 for k, label in enumerate(chosen)]
        found = {}
        for label, reply in zip(chosen, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                found[label] = {"label": label, "strengths": [str(x) for x in answer["strengths"]][:6],
                                "weaknesses": [str(x) for x in answer["weaknesses"]][:6]}
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        return found

    def ask_call(self, request_id: int, first: bytes, second: bytes, angle: str, max_output: int = GATE_MAX_OUTPUT) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return Call(request_id, SOL, prompts.JUDGE_SYSTEM, [
            {"type": "input_text", "text": "Reference image (target object):"}, self.target,
            {"type": "input_text", "text": "3D model 1:"}, image(first),
            {"type": "input_text", "text": "3D model 2:"}, image(second),
            {"type": "input_text", "text": prompts.JUDGE_USER.format(angle_desc=angle)}], GATE_EFFORT, max_output,
            text=prompts.judge_schema())

    def gate_reserve(self, views: int = 2) -> tuple[float, ...]:
        return tuple(self.worst(self.ask_call(0, b"", b"", angle, GATE_LOW_MAX_OUTPUT)) for angle in GATE_ANGLES[:views])

    def judge_pick(self, pool: ThreadPoolExecutor, parent: Candidate, child: Candidate, request_id: int, index: int = 0,
                   views: int = 2, max_output: int = GATE_MAX_OUTPUT) -> bool:
        if len(parent.shots) < 2 or len(child.shots) < 2:
            return False
        if LOW_BUDGET:
            max_output = min(max_output, GATE_LOW_MAX_OUTPUT)
        p12 = LOW_BUDGET and self.p12_done
        if p12:
            max_output = min(max_output, P12_ASK_MAX_OUTPUT)
        asks = ((parent.shots[0], child.shots[0], GATE_ANGLES[0], True),
                (child.shots[1], parent.shots[1], GATE_ANGLES[1], False))[:views]
        calls = [self.ask_call(request_id + offset, first, second, angle, max_output)
                 for offset, (first, second, angle, _) in enumerate(asks)]
        if p12:
            for call in calls:
                call.reserve_output, call.p12 = call.max_output_tokens, True
            if not self.p12_fits([self.p12_cost(call) for call in calls]):
                self.gate_notes = ""
                self.cut = True
                return False
        if LOW_BUDGET and not p12 and not (self.budget.allows([self.worst(call) for call in calls])
                                           and self.budget.allows_hard([self.worst(call, call.max_output_tokens) for call in calls])):
            self.gate_notes = ""
            self.cut = True
            return False
        gaps = []
        notes = []
        for (_, _, angle, parent_first), reply in zip(asks, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                one, two = answer["penalty_1"], answer["penalty_2"]
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            if not all(type(value) is int and 0 <= value <= 10 for value in (one, two)):
                continue
            gaps.append(one - two if parent_first else two - one)
            if isinstance(issues := answer.get("issues"), str):
                notes.append((f"from {angle}", parent_first, issues))
        kept = bool(gaps) and sum(gaps) / len(gaps) >= -JUDGE_DRAW
        self.gate_notes = gate_notes(notes, kept)
        return kept

    def worst(self, call: Call, output: int = 0) -> float:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        if output or call.reserve_output:
            return exact_case(call.model, text_chars, images, output or min(call.reserve_output, call.max_output_tokens))
        return worst_case(call.model, text_chars, images, call.max_output_tokens)

    def fits(self, call: Call, held: tuple[float, ...] = (), asks: tuple[float, ...] = ()) -> bool:
        return self.budget.allows([*held, self.worst(call)], keep_calls=len(asks), keep_credits=sum(asks))

    def fits_hard(self, call: Call, full: tuple[float, ...] = ()) -> bool:
        return not LOW_BUDGET or self.budget.allows_hard([*full, self.worst(call, call.max_output_tokens)])

    def under_limit(self, calls: Sequence[Call]) -> tuple[bool, ...]:
        if not LOW_BUDGET:
            return (True,) * len(calls)
        full = []
        sendable = []
        for call in calls:
            cost = self.worst(call, call.max_output_tokens)
            sendable.append(self.budget.allows_hard([*full, cost]))
            if sendable[-1]:
                full.append(cost)
        return tuple(sendable)

    def run_stage(self, pool: ThreadPoolExecutor, calls: list[Call]) -> list[Response | None]:
        admitted: list[Call | None] = []
        for call, sendable in zip(calls, self.under_limit(calls), strict=True):
            call.estimate = self.worst(call)
            if getattr(call, "p12", False):
                call.estimate = self.p12_cost(call)
                admitted.append(call if self.p12_reserve(call.estimate) else None)
                continue
            reserve = self.budget.reserve_hard if call.hard else self.budget.reserve
            admitted.append(call if sendable and reserve(call.estimate) else None)
        futures = [pool.submit(self._dispatch, call) if call is not None else None for call in admitted]
        return [future.result() if future is not None else None for future in futures]

    def _dispatch(self, call: Call) -> Response | None:
        usage = None
        params: dict[str, Any] = {
            "model": call.model,
            "store": False,
            "service_tier": "default",
            "reasoning": {"effort": call.effort},
            "max_output_tokens": min(call.max_output_tokens, WALL_CAP),
            "instructions": call.instructions,
            "input": cast(ResponseInputParam, [{"role": "user", "content": call.content}]),
        }
        if call.text is not None:
            params["text"] = call.text
        try:
            result = self._create(call.request_id, params)
            usage = result.usage
            if usage is None:
                raise CallFailed(f"call {call.request_id}: reply without usage")
            if result.status == "incomplete" and getattr(result.incomplete_details, "reason", None) == "max_output_tokens":
                self.capped.add(call.request_id)
            return result if result.status == "completed" else None
        except APIConnectionError as error:
            raise
        except APIError as error:
            raise CallFailed(f"call {call.request_id}: {error}") from error
        except ValueError as error:
            if not any(sign in str(error).lower() for sign in CREDENTIAL_SIGNS):
                raise
            raise CallFailed(f"call {call.request_id}: {error}") from error
        finally:
            self.budget.settle(call.estimate, call.model, usage, self.worst(call, call.max_output_tokens) if call.reserve_output else None)

    def _create(self, request_id: int, params: dict[str, Any]) -> Response:
        waits = iter(OVERLOAD_WAITS)
        timeouts = 0
        while True:
            try:
                return self.calls.create(request_id=request_id + self.salt, **params)
            except APITimeoutError:
                timeouts += 1
                if timeouts >= JOIN_ATTEMPTS:
                    raise
            except APIError as error:
                wait = next(waits, None)
                if wait is None or not retryable(error):
                    raise
                time.sleep(wait)

    def module_call(self, request_id: int, model: str, effort: str, extra: list[dict[str, Any]],
                    start: str = "plain") -> Call:
        target = prompts.TARGET_INVENTORY if start == "inventory" else prompts.TARGET_PROPORTIONS if start == "proportions" else prompts.TARGET
        content = [{"type": "input_text", "text": target}, self.target, *self.closeup, *extra]
        cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        return Call(request_id, model, self.instructions, content, effort, cap)

    def rewrite_call(self, request_id: int, model: str, effort: str, parent: Candidate, focus: str = "", extra: str = "",
                     patch_edit: bool = False) -> Call:
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in parent.views]
        call = self.module_call(request_id, model, effort, [
            {"type": "input_text", "text": "Current module, in order: 30 degrees left, 30 degrees right, from slightly below, from above; then the second-stage grid."},
            *views,
            {"type": "input_image", "image_url": data_url(parent.sides), "detail": "high"},
            {"type": "input_text", "text": prompts.rewrite_template("patch" if patch_edit else "full", self.plan.keep_dark).format(
                source=parent.raw, focus=prompts.REWRITE_FOCUS[focus] + extra)},
        ])
        if patch_edit:
            call.instructions = prompts.patch_instructions(self.instructions)
        if LOW_BUDGET:
            call.reserve_output = sized_output(model, effort, patch_edit, len(parent.raw) / MODULE_CHARS_PER_TOKEN,
                                               call.max_output_tokens)
        return call

    def vertex_call(self, request_id: int, raw: str, count: int) -> Call:
        call = self.module_call(request_id, SOL, VERTEX_EFFORT, [
            {"type": "input_text", "text": prompts.vertex_repair(count, VERTEX_LIMIT, VERTEX_GOAL, raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        return call

    def render_module(self, name: str, source: str, raw: str = "") -> Candidate | tuple[str, str]:
        try:
            front = self.renderer.render(source, FRONT_JUDGE)
            views = zoomed_views(front)
            grid = to_jpeg(self.renderer.render(source, GRID_VIEW))
        except RenderRejected as rejection:
            return source, rejection.detail_json
        candidate = Candidate(name, source, view_sheet(views), grid, raw, views)
        candidate.shots = judge_shots(front, 2)
        return candidate

    def modules(self, pool: ThreadPoolExecutor, calls: list[Call], names: list[str],
                bases: dict[int, str] | None = None, hold: list[float] | None = None) -> list[Candidate | None]:
        results: list[Candidate | None] = [None] * len(calls)
        rejected: list[tuple[int, str, str]] = []
        waiting = []
        for index, reply in enumerate(self.run_stage(pool, calls)):
            if reply is not None and bases is not None and index in bases:
                applied = patch.apply(bases[index], reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
                if raw is not None:
                    self.patch_ratios.append(1.0 if applied.full else _visible_tokens(reply) / max(1.0, len(bases[index]) / MODULE_CHARS_PER_TOKEN))
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is None:
                continue
            raw = fix_module(raw)
            outcome = self.render_module(names[index], self.wrap(raw), raw)
            if isinstance(outcome, tuple) and not self.renderer.over(CHAIN_ROOM + 2):
                restored = restore_argument(raw, outcome[1])
                if restored is not None:
                    checked = self.render_module(names[index], self.wrap(restored), restored)
                    if isinstance(checked, Candidate):
                        outcome = checked
            if isinstance(outcome, Candidate):
                outcome.notes = reply.output_text.split("```")[0].strip()[:2000]
                results[index] = outcome
                waiting += calls[index].asks
            else:
                rejected.append((index, raw, outcome[1]))
        oversized = [(i, raw, error) for i, raw, error in rejected if vertex_count(error) or groupable(error)]
        if self.renderer.over(CHAIN_ROOM):
            rejected = []
        repairs = [
            self.vertex_call(calls[index].request_id + REPAIR_OFFSET, raw, vertex_count(errors)) if vertex_count(errors) else
            self.module_call(calls[index].request_id + REPAIR_OFFSET, SOL, calls[index].effort, [
                {"type": "input_text", "text": prompts.REPAIR.format(errors=errors, source=raw)}])
            for index, raw, errors in rejected
        ]
        if LOW_BUDGET:
            held = [*waiting]
            sent = []
            for item, repair in zip(rejected, repairs, strict=True):
                repair.reserve_output = sized_output(repair.model, repair.effort, bool(vertex_count(item[2])),
                                                     len(item[1]) / MODULE_CHARS_PER_TOKEN, repair.max_output_tokens)
                need = calls[item[0]].asks
                if self.fits(repair, tuple(held), need) and self.fits_hard(repair):
                    held += [self.worst(repair), *need]
                    sent.append((item, repair))
            rejected, repairs = [item for item, _ in sent], [repair for _, repair in sent]
        if hold is not None:
            admitted: list[tuple[tuple[int, str, str], Call]] = []
            for item, call in zip(rejected, repairs, strict=True):
                if self.budget.allows([*(estimate(c) for _, c in admitted), estimate(call), *hold], keep_calls=TAIL_KEEP_CALLS,
                                      keep_credits=self.end_reserve):
                    admitted.append((item, call))
            rejected, repairs = [item for item, _ in admitted], [call for _, call in admitted]
        for (index, rejected_raw, errors), reply in zip(rejected, self.run_stage(pool, repairs), strict=True):
            if reply is not None and vertex_count(errors):
                applied = patch.apply(rejected_raw, reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is not None:
                raw = fix_module(raw)
                outcome = self.render_module(names[index], self.wrap(raw), raw)
                if isinstance(outcome, Candidate):
                    results[index] = outcome
        for index, raw, errors in oversized:
            if results[index] is None:
                results[index] = self.compact(names[index], raw, errors)
        return results

    @staticmethod
    def parse_judgement(labels: dict[str, Candidate], replies: list[Response | None]) -> dict[str, Judgement]:
        scores: dict[str, list[float]] = {}
        fixes: dict[str, list[str]] = {}
        for reply in replies:
            if reply is None:
                continue
            try:
                entries = json.loads(reply.output_text)["candidates"]
            except (ValueError, KeyError, TypeError):
                continue
            seen = set()
            for entry in entries:
                label = entry.get("label")
                if label not in labels or label in seen:
                    continue
                seen.add(label)
                penalties = [entry[k] for k in ("front_left", "front_right", "front_below", "front_above")]
                score = sum(min(10, max(0, int(p))) for p in penalties) / 4
                if int(entry["garbage_sides"]) >= 3:
                    score += GARBAGE_PENALTY
                if "grid" in entry:
                    score += GRID_WEIGHT * min(10, max(0, int(entry["grid"])))
                scores.setdefault(label, []).append(score)
                fixes.setdefault(label, []).extend(str(f) for f in entry.get("fixes", [])[:6])
        return {
            labels[label].name: Judgement(sum(values) / len(values), list(dict.fromkeys(fixes[label]))[:8])
            for label, values in scores.items()
        }

    def scores(self, pool: ThreadPoolExecutor, candidates: list[Candidate], request_id: int,
               instructions: str = prompts.SELECT_CLOSE) -> dict[str, Judgement]:
        ordered = candidates.copy()
        random.Random(f"{self.seed}:{self.digest}:{request_id}").shuffle(ordered)
        labels = {chr(65 + i): candidate for i, candidate in enumerate(ordered)}
        maps = [labels, labels]
        sequences = [list(labels), list(reversed(labels))]
        calls = []
        for offset, (labels, order) in enumerate(zip(maps, sequences, strict=True)):
            content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
            for label in order:
                content += [
                    {"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"},
                    {"type": "input_image", "image_url": data_url(labels[label].front), "detail": "high"},
                    {"type": "input_text", "text": f"CANDIDATE {label} GRID:"},
                    {"type": "input_image", "image_url": data_url(labels[label].sides), "detail": "high"},
                ]
            calls.append(Call(request_id + offset, SOL, instructions, content, SELECT_EFFORT, SELECT_MAX_OUTPUT,
                              text=prompts.select_close_schema(list(labels))))
        replies = self.run_stage(pool, calls)
        judgements = self.parse_judgement(maps[0], replies)
        for candidate in candidates:
            if candidate.name in judgements:
                candidate.fixes = judgements[candidate.name].fixes
        return judgements

    def select(self, pool: ThreadPoolExecutor, candidates: list[Candidate], parents: set[str], keep: int,
               request_id: int) -> list[Candidate]:
        if len(candidates) <= keep:
            return candidates
        judgements = self.scores(pool, candidates, request_id)
        if not judgements and parents:
            return ([c for c in candidates if c.name in parents] + [c for c in candidates if c.name not in parents])[:keep]

        def rank(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            score = judgement.score if judgement else 99.0
            return (score + (PARENT_MARGIN if candidate.name in parents else 0.0), index)

        return [candidate for _, candidate in sorted(enumerate(candidates), key=rank)[:keep]]


    def read_text(self, pool: ThreadPoolExecutor) -> str:
        content = [{"type": "input_text", "text": prompts.TR_USER}, self.target, *self.closeup]
        call = Call(TEXT_READ_ID, SOL, prompts.TR_SYSTEM, content, "high", 16384, text=prompts.tr_schema())
        try:
            reply = self.run_stage(pool, [call])[0]
            items = json.loads(reply.output_text)["texts"] if reply is not None else []
        except (ValueError, TypeError, KeyError, AttributeError):
            return ""
        if not isinstance(items, list):
            return ""
        items = [item for item in items[:12] if isinstance(item, dict) and isinstance(item.get("text"), str)]
        agreed = None
        if any(readable(item["text"]) for item in items):
            check = Call(TEXT_CHECK_ID, SOL, prompts.TR_SYSTEM, content, "max", 16384, text=prompts.tr_schema())
            try:
                second = self.run_stage(pool, [check])[0]
                checked = json.loads(second.output_text)["texts"] if second is not None else None
                if isinstance(checked, list):
                    agreed = {text_key(c["text"]) for c in checked if isinstance(c, dict) and isinstance(c.get("text"), str)}
            except (ValueError, TypeError, KeyError, AttributeError):
                agreed = None
        lines = []
        for item in items:
            text = item["text"].strip()
            if agreed is not None and text_key(text) not in agreed:
                continue
            if readable(text):
                lines.append(f'- "{text}" on {item.get("where", "")}; colour: {item.get("colour", "")}; style: '
                             f'{item.get("style", "")}; size: {item.get("size", "")}')
        if not lines:
            return ""
        return ("\n\nVISIBLE TEXT IN THE PHOTO (read once from the photo, letter by letter): reproduce every item below exactly as "
                "written here, letter by letter (keep unusual spellings), in the same place, colour, style and size, and keep all "
                "of it in every version of the module; never drop text that another version had.\n" + "\n".join(lines))

    def run_stages(self, plan: StagePlan) -> str:
        if not self.slant_routed:
            plan = replace(plan, steps=tuple(replace(step, nudge=step.nudge.replace(prompts.PLAYBOOK, "")) for step in plan.steps))
        self.plan = plan
        self.renderer.cap = plan.render_cap
        self.wrapper = chain_wrapper(plan.fill)
        self.end_reserve = 2 * worst_case(SOL, 4000, 11, SELECT_MAX_OUTPUT)
        if LOW_BUDGET and plan.draft_keep <= 1:
            self.end_reserve = 0.0
        closeup = object_closeup(self.image)
        if closeup is not None:
            self.closeup = [{"type": "input_image", "image_url": data_url(closeup), "detail": "high"}]
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            block = self.read_text(pool)
            if block:
                self.instructions = self.instructions + block
            routed = list(plan.steps)
            calls = [self.module_call(DRAFT_ID + i, draft.model, draft.effort, [], draft.start)
                     for i, draft in enumerate(plan.drafts)]
            names = [f"d{i}" for i in range(len(calls))]
            survivors = [c for c in self.modules(pool, calls, names) if c is not None]
            if not survivors:
                calls = [self.module_call(REDRAFT_ID + i, SOL, "high", [], draft.start)
                         for i, draft in enumerate(plan.drafts[:3])]
                survivors = [c for c in self.modules(pool, calls, [f"e{i}" for i in range(len(calls))]) if c is not None]
            if not survivors and not self.renderer.over(CHAIN_ROOM):
                call = self.module_call(RESCUE_DRAFT_ID, SOL, "medium", [
                    {"type": "input_text", "text": prompts.RESCUE_DRAFT}
                ], "proportions")
                call.max_output_tokens = 16384
                if self.fits(call) and self.fits_hard(call):
                    survivors = [c for c in self.modules(pool, [call], ["rescue"]) if c is not None]
            if not survivors:
                return fallback_module(self.image)
            self.best_so_far = survivors[0].source
            drafts = survivors
            survivors = self.drafts_kept(pool, survivors, plan)
            kept = list(survivors)
            survivors = [self.merged_pick(pool, drafts, survivors[0]), *survivors[1:]]
            for round_index in range(1, plan.merge_rounds):
                merged = survivors[0]
                survivors[0] = self.merged_pick(pool, [merged, *drafts], merged, 20 * round_index)
            self.best_so_far = survivors[0].source
            steps = list(routed)
            survivors = self.run_steps(pool, survivors, routed, steps, 0, len(steps))
            survivors = self.run_tail(pool, survivors)
            winner = self.select(pool, survivors, set(), 1, FINAL_SELECT_ID)[0]
            winner = self.unstretched(pool, winner)
            shipped = self.unflagged(winner, [*survivors, *kept, *drafts])
            if shipped is None:
                shipped = self.alternate()
            if shipped is None:
                return fallback_module(self.image)
            winner = shipped
            self.best_so_far = winner.source
            with self.renderer.reserving(OPTIONAL_ROOM):
                winner = self.speed_guard(pool, winner, [*survivors, *kept, *drafts])
                self.best_so_far = winner.source
                source = self.fitted_last(winner, plan)
            return source

    def run_steps(self, pool: ThreadPoolExecutor, survivors: list[Candidate], routed: list[Step], steps: list[Step],
                  start: int, stop: int) -> list[Candidate]:
        for index in range(start, stop):
            if LOW_BUDGET and index >= 5:
                self.cut = True
                break
            if self.renderer.over(CHAIN_ROOM):
                break
            if index:
                steps[index:] = self.fit_rest(list(routed), index, survivors[0])
            step = steps[index]
            survivors = self.advance(pool, survivors, step, index)
            self.best_so_far = survivors[0].source
        return survivors

    def run_tail(self, pool: ThreadPoolExecutor, survivors: list[Candidate]) -> list[Candidate]:
        if LOW_BUDGET and self.cut:
            return survivors
        for number, step in enumerate(self.plan.tail):
            index = len(self.plan.steps) + number
            if self.renderer.over(CHAIN_ROOM) or any(_flagged(candidate.raw) for candidate in survivors):
                break
            calls: list[Call] = []
            bases: dict[int, str] = {}
            for position, parent in enumerate(survivors):
                request_id = REWRITE_BASE * (index + 1) + 10 * position
                extra = (self.gate_notes if "gate" in step.info else "") + step.nudge
                call = self.rewrite_call(request_id, *step.rewrites[0], parent, "", extra, step.patch)
                call.max_output_tokens = TAIL_MAX_OUTPUT
                if step.fallback and not (self.fits(call) and self.fits_hard(call)):
                    call = self.rewrite_call(request_id, *step.fallback, parent, "", extra, step.patch)
                    call.max_output_tokens = TAIL_MAX_OUTPUT
                if step.patch:
                    bases[position] = parent.raw
                calls.append(call)
            asks = [estimate(self.ask_call(0, b"", b"", angle, TAIL_ASK_MAX_OUTPUT))
                    for _ in survivors for angle in GATE_ANGLES[:step.gate_views]]
            if not self.budget.allows([*(estimate(call) for call in calls), *asks], keep_calls=TAIL_KEEP_CALLS,
                                      keep_credits=self.end_reserve):
                break
            if LOW_BUDGET and not self.budget.allows_hard([*(self.worst(call, call.max_output_tokens) for call in calls), *asks]):
                break
            children = self.modules(pool, calls, [f"r{index}.{position}.0" for position in range(len(survivors))],
                                    bases if step.patch else None, hold=asks)
            kept = list(survivors)
            for position, child in enumerate(children):
                if child is None:
                    continue
                child.parent = survivors[position]
                if not _flagged(child.raw) and self.judge_pick(pool, survivors[position], child,
                                                               SELECT_ID + 10 * (index + 1) + 2 * position, index,
                                                               step.gate_views, TAIL_ASK_MAX_OUTPUT):
                    kept[position] = child
                self.history.append((index, child.notes, kept[position] is child))
                self.changes.append((index, code_changes(survivors[position].raw, child.raw), kept[position] is child))
            survivors = kept
            self.best_so_far = survivors[0].source
        return survivors

    def unstretched(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not stretches_whole_object(winner.raw):
            return winner
        for request_id, text in ((9790, 'In this step change only how the proportions are made. The module scales the whole object, or the group that holds it, by different amounts along different axes. Remove that scale and build the same proportions into the parts by changing the numbers that define them: the size arguments of each geometry (widths, heights, depths, radii, lengths), the points of profiles, shapes and paths, and the positions of the parts. Do not move the stretch into another scale: no scale.set, scale.x, scale.y, scale.z or geometry.scale with different values along different axes for this. Keep every other part, color and material as it is.'), (9791, "This step has one job. The module stretches the whole object, or the group that holds all of it, with a scale that differs between the axes (a scale.set with unequal values, or a scale.x, scale.y or scale.z set on that object). Remove that scale and give the object the same final proportions through the parts themselves:\n1. Work out the factor the stretch applies along X, along Y and along Z.\n2. Change every part's own size parameters by those factors: widths, heights and depths, radii and lengths, profile and path points, extrusion depths.\n3. Move every part by the same factors: multiply each position along X, Y and Z, nested groups and instances included.\n4. For a rotated part, apply the factors along the object's axes, not along the part's own axes.\n5. Use no scale call with different values along different axes for this, on any object or geometry.\nThen check the renders against the target: the overall width, height and depth must match it as before. Keep every color, material, texture, count and detail, and the structure of the code, exactly as they are; change only the numbers this needs.")):
            call = self.rewrite_call(request_id, SOL, "xhigh", winner, "", " " + text)
            if LOW_BUDGET:
                call.reserve_output, call.hard = call.max_output_tokens, True
                if not self.budget.allows_hard([self.worst(call)], keep_calls=2):
                    break
            else:
                text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
                images = sum(1 for c in call.content if c["type"] == "input_image")
                if not self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)], keep_calls=2):
                    break
            fixed = self.modules(pool, [call], [f"fx{request_id}"])[0]
            if fixed is not None and not stretches_whole_object(fixed.raw) and not stretches_by_edits(fixed.raw) and \
                    _nonuniform_scales(fixed.raw) <= _nonuniform_scales(winner.raw):
                fixed.parent = winner.parent
                return fixed
        clean = winner.parent
        while clean is not None and (stretches_whole_object(clean.raw) or stretches_by_edits(clean.raw)):
            clean = clean.parent
        return clean if clean is not None else winner

    @staticmethod
    def unflagged(winner: Candidate, others: list[Candidate]) -> Candidate | None:
        seen: set[int] = set()
        for start in (winner, *others):
            node = start
            while node is not None and id(node) not in seen:
                seen.add(id(node))
                if not stretches_whole_object(node.raw) and not stretches_by_edits(node.raw):
                    return node
                node = node.parent
        return None

    def alternate(self) -> Candidate | None:
        for raw, source in reversed(self.alternates):
            if not raw or _flagged(raw):
                continue
            work = texcost.texture_work(raw)
            if work is not None and work.ms < texcost.LIMIT_MS:
                return Candidate("alternate", source, b"", b"", raw)
        return None

    def speed_guard(self, pool: ThreadPoolExecutor, winner: Candidate, others: list[Candidate]) -> Candidate:
        if not winner.raw:
            return winner
        work = texcost.texture_work(winner.raw)
        if work is None or work.ms < texcost.LIMIT_MS:
            return winner
        fast = self.speed_repair(pool, winner, work)
        if fast is not None:
            return fast
        seen = {id(winner)}
        checked = 0
        for start in (winner.parent, *others):
            node = start
            while node is not None and id(node) not in seen and checked < SPEED_FALLBACKS:
                seen.add(id(node))
                if node.raw and not _flagged(node.raw):
                    checked += 1
                    earlier = texcost.texture_work(node.raw)
                    if earlier is not None and earlier.ms < texcost.LIMIT_MS:
                        return node
                node = node.parent
        return winner

    def speed_repair(self, pool: ThreadPoolExecutor, winner: Candidate, work: texcost.Work) -> Candidate | None:
        call = self.module_call(SPEED_REPAIR_ID, SOL, "high", [
            {"type": "input_text", "text": prompts.speed_repair(work.heaviest(SPEED_HINTS), winner.raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        call.max_output_tokens = TAIL_MAX_OUTPUT
        if LOW_BUDGET:
            call.reserve_output, call.hard = call.max_output_tokens, True
            if not self.budget.allows_hard([self.worst(call)]):
                return None
        elif not self.budget.allows([self.worst(call)]):
            return None
        reply = self.run_stage(pool, [call])[0]
        if reply is None:
            return None
        applied = patch.apply(winner.raw, reply.output_text, extract_source)
        raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
        raw = fix_module(raw) if raw is not None else None
        if raw is None or _flagged(raw) or _nonuniform_scales(raw) > _nonuniform_scales(winner.raw):
            return None
        after = texcost.texture_work(raw)
        if after is None or after.ms >= texcost.LIMIT_MS:
            return None
        source = self.wrap(raw)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return None
        return Candidate(f"{winner.name}.fast", source, b"", b"", raw, parent=winner)

    def fitted_last(self, winner: Candidate, plan: StagePlan) -> str:
        if not winner.raw:
            return winner.source
        wrapper = chain_wrapper(plan.fill, True)
        source = self.wrap(winner.raw, wrapper)
        try:
            front = self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return winner.source
        return tilt.pitch(self.renderer.render, self.image, source, front, FRONT_JUDGE)

    def drafts_kept(self, pool: ThreadPoolExecutor, drafts: list[Candidate], plan: StagePlan) -> list[Candidate]:
        ordered = self.select(pool, drafts, set(), len(drafts) - 1 if len(drafts) > plan.draft_keep else plan.draft_keep, SELECT_ID)
        if len(drafts) <= plan.draft_keep:
            return ordered
        kept, starts = [], set()
        for draft in ordered:
            start = plan.drafts[int(draft.name[1:])].start
            if start not in starts:
                starts.add(start)
                kept.append(draft)
        kept += [draft for draft in ordered if draft not in kept]
        return kept[:plan.draft_keep]

    def advance(self, pool: ThreadPoolExecutor, survivors: list[Candidate], step: Step, index: int) -> list[Candidate]:
        if self.p12_done:
            self.cut = True
            return survivors
        select_id = SELECT_ID + 10 * (index + 1)
        calls, names, owners = [], [], []
        made: list[tuple[Candidate, str, str]] = []
        bases: dict[int, str] = {}
        asks = tuple(self.gate_reserve(step.gate_views)) if LOW_BUDGET else ()
        held = []
        full = []
        for position, parent in enumerate(survivors):
            focus = step.focus[position % len(step.focus)] if step.focus else ""
            for number, (model, effort) in enumerate(step.rewrites):
                request_id = REWRITE_BASE * (index + 1) + 10 * position + number
                extra = (self.gate_notes if "gate" in step.info else "") + step.nudge
                call = self.rewrite_call(request_id, model, effort, parent, focus, extra, step.patch)
                if step.fallback and not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full))):
                    call = self.rewrite_call(request_id, *step.fallback, parent, focus, extra, step.patch)
                if LOW_BUDGET:
                    if not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full))):
                        continue
                    if step.patch and index == P12_STEP and not self.p12_done:
                        call = self.p12_swap(call, request_id, parent, focus, extra, len(asks), tuple(full))
                    held += [self.worst(call), *asks]
                    full.append(self.worst(call, call.max_output_tokens))
                    call.asks = asks
                if step.patch:
                    bases[len(calls)] = parent.raw
                calls.append(call)
                names.append(f"r{index}.{position}.{number}")
                made.append((parent, focus, extra))
                owners.append(position)
        if any(one.model == ASTRA62 for one in calls):
            self.p12_done = True
        sent = self.budget.calls
        children = self.modules(pool, calls, names, bases if step.patch else None)
        if self.p12_done and all(child is None for child, one in zip(children, calls, strict=True) if one.model == ASTRA62):
            self.p12_done = False
        if LOW_BUDGET and (self.budget.calls == sent or any((one.model, one.effort) not in self.plan.steps[index].rewrites
                                                             for one in calls)):
            self.cut = True
        for k, call in enumerate(calls):
            if (children[k] is not None or call.request_id not in self.capped or call.effort != "max" or step.patch
                    or not step.fallback or step.fallback[1] == "max"):
                continue
            parent, focus, extra = made[k]
            again = self.rewrite_call(call.request_id + WALL_RESEND_OFFSET, *step.fallback, parent, focus, extra, step.patch)
            if LOW_BUDGET:
                waiting = tuple(ask for child, one in zip(children, calls, strict=True) if child is not None for ask in one.asks)
                if not (self.fits(again, waiting, asks) and self.fits_hard(again)):
                    continue
                again.asks = asks
                self.cut = True
            children[k] = self.modules(pool, [again], [names[k]])[0]
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                child.parent = survivors[owner]
        kept = list(survivors)
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                if self.judge_pick(pool, survivors[owner], child, select_id + 2 * owner, index, step.gate_views):
                    kept[owner] = child
                else:
                    self.alternates.append((child.raw, child.source))
                self.history.append((index, child.notes, kept[owner] is child))
                self.changes.append((index, code_changes(survivors[owner].raw, child.raw), kept[owner] is child))
        return kept

    def p12_swap(self, call: Call, request_id: int, parent: Candidate, focus: str, extra: str, views: int,
                 full: tuple[float, ...]) -> Call:
        astra = self.rewrite_call(request_id, ASTRA62, P12_EFFORT, parent, focus, extra, True)
        astra.max_output_tokens = P12_MAX_OUTPUT
        astra.reserve_output, astra.p12 = P12_MAX_OUTPUT, True
        asks = [self.p12_cost(self.ask_call(0, b"", b"", angle, P12_ASK_MAX_OUTPUT))
                for angle in GATE_ANGLES[:views]]
        return astra if self.p12_fits([*full, self.p12_cost(astra), *asks]) else call

    def p12_cost(self, call: Call) -> float:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        return call_credits(call.model, int(text_chars / P12_CHARS_PER_TOKEN) + images * P12_TOKENS_PER_IMAGE,
                            call.max_output_tokens)

    def p12_fits(self, estimates: Sequence[float]) -> bool:
        with self.budget._lock:
            return (self.budget.calls + self.budget._reserved_calls + len(estimates) <= CALL_LIMIT
                    and self.budget.credits + self.budget._reserved_credits + sum(estimates) <= CREDIT_LIMIT - P12_ROOM)

    def p12_reserve(self, estimate: float) -> bool:
        with self.budget._lock:
            if (self.budget.calls + self.budget._reserved_calls + 1 > CALL_LIMIT
                    or self.budget.credits + self.budget._reserved_credits + estimate > CREDIT_LIMIT - P12_ROOM):
                return False
            self.budget._reserved_calls += 1
            self.budget._reserved_credits += estimate
            return True

    @staticmethod
    def best(candidates: list[Candidate], judgements: dict[str, Judgement]) -> Candidate:
        def key(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            return (judgement.score if judgement else 99.0, index)

        return min(enumerate(candidates), key=key)[1]


def run(image: bytes, seed: int, calls: ModelCalls, renderer: Renderer, plan: StagePlan) -> str | None:
    pipeline = Pipeline(image, seed, calls, renderer)
    try:
        return pipeline.run_stages(plan)
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
        raise
    except Exception:
        shipped = pipeline.best_so_far
        if shipped and not stretches_whole_object(shipped) and not stretches_by_edits(shipped):
            return shipped
        return fallback_module(image)


ROUND_COST = {("gpt-6-astra", "high"): (494, 10313), ("gpt-6.2-sol", "xhigh"): (10712, 9125), ("gpt-6.2-sol", "high"): (748, 9575)}
SELECT_CALL_CREDITS = 15731
MODULE_GROWTH = 1.15


MODULE_CHARS_PER_TOKEN = 2.85
PATCH_FLOOR = 0.4
PATCH_PRIOR = 0.6


def readable(text: object) -> bool:
    text = str(text).strip()
    return bool(text) and "illegible" not in text.lower() and not (text.startswith("[") and text.endswith("]"))


def text_key(text: object) -> str:
    return "".join(str(text).split()).casefold()


def judge_shots(front: bytes, count: int = 4) -> list[bytes]:
    image = Image.open(io.BytesIO(front)).convert("RGB")
    width, height = image.size
    shots = []
    origins = ((0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2))
    for x, y in origins[:count]:
        buffer = io.BytesIO()
        image.crop((x, y, x + width // 2, y + height // 2)).save(buffer, "PNG")
        shots.append(buffer.getvalue())
    return shots


def gate_notes(asks: list[tuple[str, bool, str]], kept_child: bool) -> str:
    other = "the version before it" if kept_child else "a rewrite the judge rejected"
    lines = []
    for where, parent_first, issues in asks:
        issues = issues.strip()
        if not issues:
            continue
        current = 1 if parent_first != kept_child else 2
        lines.append(f"- {where}: Model {current} is the current module, Model {3 - current} is {other}. {issues[:900]}")
    return prompts.GATE_NOTES.format(notes="\n".join(lines)) if lines else ""


def _visible_tokens(reply: object) -> int:
    usage = getattr(reply, "usage", None)
    if usage is None:
        return 0
    get = (lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))
    out = get(usage, "output_tokens") or 0
    details = get(usage, "output_tokens_details")
    reasoning = (get(details, "reasoning_tokens") or 0) if details is not None else 0
    return max(0, int(out) - int(reasoning))


def code_changes(old: str, new: str, limit: int = 10) -> str:
    lines = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
             if line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip()]
    shown = [f"  {line[0]} {line[1:].strip()[:110]}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"  ... and {len(lines) - limit} more changed lines")
    return "\n".join(shown) if shown else "  (no code change)"


def groupable(errors: str) -> bool:
    try:
        found = json.loads(errors)
        failures = found["failures"]
        rules = {f["rule"] for f in failures}
        metrics = found["metrics"]
        return (rules in ({"DRAW_CALL_LIMIT_EXCEEDED"}, {"DRAW_CALL_LIMIT_EXCEEDED", "VERTEX_LIMIT_EXCEEDED"})
                and all(f["stage"] == "post_validation" for f in failures)
                and 200 < metrics["drawCalls"] <= 4096 and 0 < metrics["vertices"] <= 700000
                and 0 <= metrics["instances"] < 50000)
    except (ValueError, TypeError, KeyError):
        return False


def vertex_count(errors: str) -> int:
    try:
        found = json.loads(errors)
        rules = {str(failure["rule"]) for failure in found["failures"]}
        count = (found.get("metrics") or {}).get("vertices")
        if not isinstance(count, int):
            count = int(str(found["failures"][0]["detail"]).split(">")[0].strip())
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return 0
    return count if rules == {"VERTEX_LIMIT_EXCEEDED"} and count > VERTEX_LIMIT else 0


def estimate(call: Call) -> float:
    text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
    images = sum(1 for c in call.content if c["type"] == "input_image")
    return worst_case(call.model, text_chars, images, call.max_output_tokens)


def _flagged(raw: str) -> bool:
    return stretches_whole_object(raw) or stretches_by_edits(raw)

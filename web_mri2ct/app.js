/* PIGMENT-MRI2CT v5 — 100% Zero-Server Browser WebGPU / WASM Runtime & 60-FPS Explorer */
const MODEL_SHAPE = [128, 160, 96];
const MODEL_URL = "model/pigment_mri2ct_v5_browser_10.4m_fp32.onnx";
const FALLBACK_MODEL_URL = "model/pigment_mri2ct_lite_10.4m.onnx";

let ortSession = null;
let loadedEP = null;
let hasWebGPU = false;

let liveState = null; // { origShape, affine, rawHeader, lo, hi, cropShape, t1_128, hu_128, fileName }
let expIndex = [];
let expCache = {};

const $ = (id) => document.getElementById(id);

/* ── Tabs ── */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "explorer") ensureExplorerLoaded();
  });
});

/* ── WebGPU / WASM Detection ── */
async function detectCapabilities() {
  const badge = $("backend-badge");
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) hasWebGPU = true;
    }
  } catch (_) {}
  badge.textContent = hasWebGPU ? "WebGPU Ready + WASM Fallback" : "WASM SIMD CPU Mode";
  if (hasWebGPU) badge.classList.add("pill-accent");
}

/* ── Browser Gzip Helpers ── */
async function maybeGunzip(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }
  return arrayBuffer;
}

async function gzipBytes(uint8) {
  const cs = new CompressionStream("gzip");
  const stream = new Blob([uint8]).stream().pipeThrough(cs);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/* ── Pure-JS NIfTI-1 Parser & Writer ── */
function parseNifti1(buf) {
  const dv = new DataView(buf);
  const sizeofHdr = dv.getInt32(0, true);
  const little = sizeofHdr === 348;
  const ndim = dv.getInt16(40, little);
  const nx = dv.getInt16(42, little);
  const ny = dv.getInt16(44, little);
  const nz = dv.getInt16(46, little);
  const datatype = dv.getInt16(70, little);
  const voxOffset = Math.max(352, Math.round(dv.getFloat32(108, little)));
  let slope = dv.getFloat32(112, little);
  let inter = dv.getFloat32(116, little);
  if (!Number.isFinite(slope) || slope === 0) slope = 1.0;
  if (!Number.isFinite(inter)) inter = 0.0;

  const n = nx * ny * nz;
  const out = new Float32Array(n);
  const bpe = { 2: 1, 4: 2, 8: 4, 16: 4, 64: 8, 256: 1, 512: 2, 768: 4 }[datatype];
  if (!bpe) throw new Error(`Unsupported NIfTI datatype code ${datatype}`);

  for (let i = 0; i < n; i++) {
    const off = voxOffset + i * bpe;
    let v = 0;
    if (datatype === 2) v = dv.getUint8(off);
    else if (datatype === 4) v = dv.getInt16(off, little);
    else if (datatype === 8) v = dv.getInt32(off, little);
    else if (datatype === 16) v = dv.getFloat32(off, little);
    else if (datatype === 64) v = dv.getFloat64(off, little);
    else if (datatype === 256) v = dv.getInt8(off);
    else if (datatype === 512) v = dv.getUint16(off, little);
    else if (datatype === 768) v = dv.getUint32(off, little);
    out[i] = Number.isFinite(v) ? v * slope + inter : 0.0;
  }
  const hdrCopy = new Uint8Array(buf.slice(0, 352));
  return { shape: [nx, ny, nz], dataFOrder: out, hdrCopy, little, ndim };
}

function writeNifti1Int16(hdrCopy, shape, dataFOrderInt16) {
  const [nx, ny, nz] = shape;
  const outBuf = new ArrayBuffer(352 + dataFOrderInt16.byteLength);
  const outU8 = new Uint8Array(outBuf);
  outU8.set(hdrCopy.slice(0, 348), 0);
  const dv = new DataView(outBuf);
  dv.setInt32(0, 348, true);
  dv.setInt16(40, 3, true);
  dv.setInt16(42, nx, true);
  dv.setInt16(44, ny, true);
  dv.setInt16(46, nz, true);
  dv.setInt16(48, 1, true);
  dv.setInt16(70, 4, true);   // INT16
  dv.setInt16(72, 16, true);  // bitpix=16
  dv.setFloat32(108, 352.0, true);
  dv.setFloat32(112, 1.0, true);
  dv.setFloat32(116, 0.0, true);
  outU8.set([0x6e, 0x2b, 0x31, 0x00], 344); // "n+1\0"
  const dst = new Int16Array(outBuf, 352, dataFOrderInt16.length);
  dst.set(dataFOrderInt16);
  return outU8;
}

/* ── Fast Trilinear 3D Resampler (C-order X,Y,Z) ── */
function fOrderToCOrder(fArr, nx, ny, nz) {
  const cArr = new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    const zOffF = z * nx * ny;
    for (let y = 0; y < ny; y++) {
      const yzOffF = zOffF + y * nx;
      for (let x = 0; x < nx; x++) {
        cArr[(x * ny + y) * nz + z] = fArr[yzOffF + x];
      }
    }
  }
  return cArr;
}

function cOrderToFOrderInt16(cArr, nx, ny, nz) {
  const fArr = new Int16Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    const zOffF = z * nx * ny;
    for (let y = 0; y < ny; y++) {
      const yzOffF = zOffF + y * nx;
      for (let x = 0; x < nx; x++) {
        const v = Math.round(cArr[(x * ny + y) * nz + z]);
        fArr[yzOffF + x] = v < -1024 ? -1024 : v > 2048 ? 2048 : v;
      }
    }
  }
  return fArr;
}

function resampleTrilinear(src, sShape, dShape) {
  const [sx, sy, sz] = sShape;
  const [dx, dy, dz] = dShape;
  const dst = new Float32Array(dx * dy * dz);
  const rx = (sx - 1) / Math.max(1, dx - 1);
  const ry = (sy - 1) / Math.max(1, dy - 1);
  const rz = (sz - 1) / Math.max(1, dz - 1);
  const sStrideX = sy * sz;

  for (let x = 0; x < dx; x++) {
    const gx = x * rx;
    const x0 = Math.min(sx - 1, gx | 0), x1 = Math.min(sx - 1, x0 + 1);
    const fx = gx - x0;
    const ox0 = x0 * sStrideX, ox1 = x1 * sStrideX;
    for (let y = 0; y < dy; y++) {
      const gy = y * ry;
      const y0 = Math.min(sy - 1, gy | 0), y1 = Math.min(sy - 1, y0 + 1);
      const fy = gy - y0;
      const o00 = ox0 + y0 * sz, o01 = ox0 + y1 * sz;
      const o10 = ox1 + y0 * sz, o11 = ox1 + y1 * sz;
      const dBase = (x * dy + y) * dz;
      for (let z = 0; z < dz; z++) {
        const gz = z * rz;
        const z0 = Math.min(sz - 1, gz | 0), z1 = Math.min(sz - 1, z0 + 1);
        const fz = gz - z0;
        const c00 = src[o00 + z0] * (1 - fz) + src[o00 + z1] * fz;
        const c01 = src[o01 + z0] * (1 - fz) + src[o01 + z1] * fz;
        const c10 = src[o10 + z0] * (1 - fz) + src[o10 + z1] * fz;
        const c11 = src[o11 + z0] * (1 - fz) + src[o11 + z1] * fz;
        const c0 = c00 * (1 - fy) + c01 * fy;
        const c1 = c10 * (1 - fy) + c11 * fy;
        dst[dBase + z] = c0 * (1 - fx) + c1 * fx;
      }
    }
  }
  return dst;
}

function preprocessT1COrder(cArr, shape) {
  const [nx, ny, nz] = shape;
  const n = cArr.length;
  // Subsample percentiles for speed
  const step = Math.max(1, Math.floor(n / 60000));
  const samp = [];
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < n; i += step) {
    const v = cArr[i];
    samp.push(v);
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  samp.sort((a, b) => a - b);
  const bgThr = samp[Math.floor(samp.length * 0.15)] + 1e-4 * (mx - mn);

  let x0 = nx, y0 = ny, z0 = nz, x1 = 0, y1 = 0, z1 = 0, fgCnt = 0;
  for (let x = 0; x < nx; x++) {
    for (let y = 0; y < ny; y++) {
      const base = (x * ny + y) * nz;
      for (let z = 0; z < nz; z++) {
        if (cArr[base + z] > bgThr) {
          fgCnt++;
          if (x < x0) x0 = x; if (x > x1) x1 = x;
          if (y < y0) y0 = y; if (y > y1) y1 = y;
          if (z < z0) z0 = z; if (z > z1) z1 = z;
        }
      }
    }
  }
  const lo = fgCnt > 1000 ? [Math.max(0, x0 - 4), Math.max(0, y0 - 4), Math.max(0, z0 - 4)] : [0, 0, 0];
  const hi = fgCnt > 1000 ? [Math.min(nx, x1 + 5), Math.min(ny, y1 + 5), Math.min(nz, z1 + 5)] : [nx, ny, nz];
  const cs = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
  const crop = new Float32Array(cs[0] * cs[1] * cs[2]);
  const fgSamp = [];
  for (let x = 0; x < cs[0]; x++) {
    for (let y = 0; y < cs[1]; y++) {
      const sBase = ((x + lo[0]) * ny + (y + lo[1])) * nz + lo[2];
      const dBase = (x * cs[1] + y) * cs[2];
      for (let z = 0; z < cs[2]; z++) {
        const v = cArr[sBase + z];
        crop[dBase + z] = v;
        if (v > bgThr && ((x + y + z) & 7) === 0) fgSamp.push(v);
      }
    }
  }
  fgSamp.sort((a, b) => a - b);
  const p1 = fgSamp.length > 50 ? fgSamp[Math.floor(fgSamp.length * 0.01)] : mn;
  const p99 = fgSamp.length > 50 ? fgSamp[Math.floor(fgSamp.length * 0.992)] : mx;
  const span = Math.max(p99 - p1, 1e-5);
  for (let i = 0; i < crop.length; i++) {
    const v = (crop[i] - p1) / span;
    crop[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  const t1_128 = resampleTrilinear(crop, cs, MODEL_SHAPE);
  return { lo, hi, cropShape: cs, t1_128 };
}

/* ── ONNXRuntime-Web Session Loader ── */
async function ensureSession(epChoice) {
  const want = epChoice === "auto" ? (hasWebGPU ? "webgpu" : "wasm") : epChoice;
  if (ortSession && loadedEP === want) return ortSession;

  setLiveProgress(15, `Loading MRI2CT v5-Browser ONNX (${want.toUpperCase()})…`);
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

  if (want === "webgpu") {
    try {
      ortSession = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["webgpu"] });
      loadedEP = "webgpu";
      return ortSession;
    } catch (e) {
      console.warn("WebGPU session failed, falling back to WASM:", e);
      setLiveProgress(25, "WebGPU unavailable on this driver — switching seamlessly to WASM SIMD…");
    }
  }
  ortSession = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
  loadedEP = "wasm";
  return ortSession;
}

function setLiveProgress(pct, msg) {
  $("live-progress").style.width = `${pct}%`;
  $("live-status").textContent = msg;
}

/* ── Canvas Rendering Helpers (Grayscale + RdBu Error) ── */
function drawSlice2D(canvas, data, w, h, mode, lo, hi, zoomOn = false) {
  let x0 = 0, x1 = w, y0 = 0, y1 = h;
  if (zoomOn) {
    x0 = Math.floor(w * 0.14); x1 = Math.floor(w * 0.72);
    y0 = Math.floor(h * 0.14); y1 = Math.floor(h * 0.68);
  }
  const cw = x1 - x0, ch = y1 - y0;
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(cw, ch);
  const px = img.data;
  const span = Math.max(hi - lo, 1e-5);

  for (let r = 0; r < ch; r++) {
    const sr = r + y0;
    for (let c = 0; c < cw; c++) {
      const v = data[sr * w + (c + x0)];
      const idx = (r * cw + c) * 4;
      if (mode === "err") {
        // RdBu_r around 0 in [-120, +120]
        const t = Math.max(-1, Math.min(1, v / 120.0));
        if (t >= 0) {
          px[idx] = 255;
          px[idx + 1] = Math.round(255 * (1 - t * 0.85));
          px[idx + 2] = Math.round(255 * (1 - t * 0.85));
        } else {
          const u = -t;
          px[idx] = Math.round(255 * (1 - u * 0.85));
          px[idx + 1] = Math.round(255 * (1 - u * 0.75));
          px[idx + 2] = 255;
        }
      } else {
        const g = Math.max(0, Math.min(255, Math.round(((v - lo) / span) * 255)));
        px[idx] = g; px[idx + 1] = g; px[idx + 2] = g;
      }
      px[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function sliceRot90(vol, shape, plane, idx) {
  const [nx, ny, nz] = shape;
  if (plane === "Axial") {
    const z = Math.max(0, Math.min(nz - 1, idx));
    const w = nx, h = ny; // rot90(nx, ny) -> rows=ny, cols=nx
    const out = new Float32Array(w * h);
    for (let x = 0; x < nx; x++) {
      for (let y = 0; y < ny; y++) {
        out[(ny - 1 - y) * nx + x] = vol[(x * ny + y) * nz + z];
      }
    }
    return { data: out, w, h };
  } else if (plane === "Coronal") {
    const y = Math.max(0, Math.min(ny - 1, idx));
    const w = nx, h = nz;
    const out = new Float32Array(w * h);
    for (let x = 0; x < nx; x++) {
      for (let z = 0; z < nz; z++) {
        out[(nz - 1 - z) * nx + x] = vol[(x * ny + y) * nz + z];
      }
    }
    return { data: out, w, h };
  } else {
    const x = Math.max(0, Math.min(nx - 1, idx));
    const w = ny, h = nz;
    const out = new Float32Array(w * h);
    for (let y = 0; y < ny; y++) {
      for (let z = 0; z < nz; z++) {
        out[(nz - 1 - z) * ny + y] = vol[(x * ny + y) * nz + z];
      }
    }
    return { data: out, w, h };
  }
}

function renderLiveTriplanar() {
  if (!liveState || !liveState.hu_128) return;
  const lo = parseFloat($("live-lo").value);
  const hi = parseFloat($("live-hi").value);
  const ax = parseInt($("live-ax").value, 10);
  const co = parseInt($("live-co").value, 10);
  const sa = parseInt($("live-sa").value, 10);

  for (const [plane, idx, c1, c2] of [
    ["Axial", ax, "c-live-t1-ax", "c-live-ct-ax"],
    ["Coronal", co, "c-live-t1-co", "c-live-ct-co"],
    ["Sagittal", sa, "c-live-t1-sa", "c-live-ct-sa"],
  ]) {
    const s1 = sliceRot90(liveState.t1_128, MODEL_SHAPE, plane, idx);
    const s2 = sliceRot90(liveState.hu_128, MODEL_SHAPE, plane, idx);
    drawSlice2D($(c1), s1.data, s1.w, s1.h, "gray", 0, 1);
    drawSlice2D($(c2), s2.data, s2.w, s2.h, "gray", lo, hi);
  }
}

/* ── Live File Handling & Inference ── */
async function loadNiftiArrayBuffer(buf, name) {
  setLiveProgress(10, `Parsing ${name} locally…`);
  const raw = await maybeGunzip(buf);
  const nii = parseNifti1(raw);
  const cArr = fOrderToCOrder(nii.dataFOrder, nii.shape[0], nii.shape[1], nii.shape[2]);
  const prep = preprocessT1COrder(cArr, nii.shape);
  liveState = {
    origShape: nii.shape,
    hdrCopy: nii.hdrCopy,
    lo: prep.lo,
    hi: prep.hi,
    cropShape: prep.cropShape,
    t1_128: prep.t1_128,
    hu_128: null,
    fileName: name,
  };
  $("file-label").textContent = `${name} (${nii.shape.join("×")})`;
  $("btn-run-live").disabled = false;
  $("btn-download-nii").disabled = true;
  setLiveProgress(20, `Loaded ${name} locally. Click "Synthesize Full-HU 3D CT".`);
}

async function runLiveInference() {
  if (!liveState) return;
  const btn = $("btn-run-live");
  btn.disabled = true;
  try {
    const t0 = performance.now();
    const ep = $("live-ep").value;
    const styleId = BigInt(parseInt($("live-style").value, 10));
    const sess = await ensureSession(ep);
    setLiveProgress(55, `Synthesizing 3D Full-HU CT in browser (${loadedEP.toUpperCase()})…`);
    await new Promise((r) => setTimeout(r, 30));

    const t1Tensor = new ort.Tensor("float32", liveState.t1_128, [1, 1, ...MODEL_SHAPE]);
    const stTensor = new ort.Tensor("int64", BigInt64Array.from([styleId]), [1]);
    let out = await sess.run({ t1_mri: t1Tensor, style_id: stTensor });
    let hu = new Float32Array(out.ct_hu.data);

    // Self-healing guard: if WebGPU driver silently produced flat/blank output, auto-retry on WASM SIMD!
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < hu.length; i += 31) {
      const v = hu[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    if (loadedEP === "webgpu" && (!Number.isFinite(mx - mn) || (mx - mn) < 100.0)) {
      console.warn("WebGPU produced flat output (span=" + (mx - mn) + "), auto-retrying on WASM SIMD...");
      setLiveProgress(45, "WebGPU 3D shader unsupported on this driver — re-running seamlessly on WASM SIMD…");
      const wasmSess = await ensureSession("wasm");
      out = await wasmSess.run({ t1_mri: t1Tensor, style_id: stTensor });
      hu = new Float32Array(out.ct_hu.data);
    }
    liveState.hu_128 = hu;

    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    $("live-viewer-card").style.display = "block";
    $("btn-download-nii").disabled = false;
    renderLiveTriplanar();
    setLiveProgress(100, `Done in ${dt}s (${loadedEP.toUpperCase()}, 100% client-side, 0 bytes uploaded).`);
  } catch (err) {
    console.error(err);
    setLiveProgress(0, `Error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function downloadLiveNifti() {
  if (!liveState || !liveState.hu_128) return;
  setLiveProgress(85, "Projecting Full-HU CT to native MRI grid & compressing .nii.gz…");
  await new Promise((r) => setTimeout(r, 20));
  const [nx, ny, nz] = liveState.origShape;
  const full = new Float32Array(nx * ny * nz).fill(-1024.0);
  const huCrop = resampleTrilinear(liveState.hu_128, MODEL_SHAPE, liveState.cropShape);
  const [lx, ly, lz] = liveState.lo;
  const [cx, cy, cz] = liveState.cropShape;
  for (let x = 0; x < cx; x++) {
    for (let y = 0; y < cy; y++) {
      const sB = (x * cy + y) * cz;
      const dB = ((x + lx) * ny + (y + ly)) * nz + lz;
      for (let z = 0; z < cz; z++) full[dB + z] = huCrop[sB + z];
    }
  }
  const fI16 = cOrderToFOrderInt16(full, nx, ny, nz);
  const niiU8 = writeNifti1Int16(liveState.hdrCopy, liveState.origShape, fI16);
  const gz = await gzipBytes(niiU8);
  const blob = new Blob([gz], { type: "application/gzip" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `pigment_mri2ct_style${$("live-style").value}.nii.gz`;
  a.click();
  setLiveProgress(100, "Downloaded native-grid Full-HU .nii.gz CT.");
}

/* ── Tab 2: 60-FPS Locked-Test Explorer ── */
async function ensureExplorerLoaded() {
  if (expIndex.length > 0) {
    renderExplorer();
    return;
  }
  try {
    const res = await fetch("web_samples/index.json");
    expIndex = await res.json();
    const sel = $("exp-case");
    sel.innerHTML = "";
    for (const item of expIndex) {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.title;
      sel.appendChild(opt);
    }
    await renderExplorer();
  } catch (e) {
    $("exp-metrics").textContent = `Could not load web_samples/index.json (${e.message}).`;
  }
}

async function fetchSampleBin(item, key) {
  const ck = `${item.id}:${key}`;
  if (expCache[ck]) return expCache[ck];
  const resp = await fetch(`web_samples/${item.id}/${key}.bin.gz`);
  const raw = await maybeGunzip(await resp.arrayBuffer());
  const arr = key === "t1" ? new Uint8Array(raw) : new Int16Array(raw);
  expCache[ck] = arr;
  return arr;
}

async function renderExplorer() {
  if (!expIndex.length) return;
  const id = $("exp-case").value || expIndex[0].id;
  const item = expIndex.find((x) => x.id === id) || expIndex[0];
  const mKey = $("exp-model").value;
  const plane = $("exp-plane").value;
  const frac = parseInt($("exp-slice").value, 10) / 100.0;
  const [lo, hi] = $("exp-preset").value.split(",").map(Number);
  const zoomOn = $("exp-zoom").checked;
  $("exp-slice-val").textContent = `${Math.round(frac * 100)}%`;

  $("exp-metrics").textContent = `Loading ${item.title} (${mKey})…`;
  const [t1, gt, pr] = await Promise.all([
    fetchSampleBin(item, "t1"),
    fetchSampleBin(item, "gt"),
    fetchSampleBin(item, mKey),
  ]);

  const sh = item.shape;
  const axisN = plane === "Axial" ? sh[2] : plane === "Coronal" ? sh[1] : sh[0];
  const idx = Math.round(frac * (axisN - 1));

  const sT1 = sliceRot90(t1, sh, plane, idx);
  const sGT = sliceRot90(gt, sh, plane, idx);
  const sPR = sliceRot90(pr, sh, plane, idx);
  const err = new Float32Array(sGT.data.length);
  let headSum = 0, headN = 0, brSum = 0, brN = 0;
  for (let i = 0; i < err.length; i++) {
    const d = sPR.data[i] - sGT.data[i];
    err[i] = d;
    if (sGT.data[i] > -500) { headSum += Math.abs(d); headN++; }
    if (sGT.data[i] > 0 && sGT.data[i] < 80) { brSum += Math.abs(d); brN++; }
  }

  $("cap-exp-pred").textContent = `${$("exp-model").selectedOptions[0].textContent.split(" (")[0]} (${lo}..${hi} HU)`;
  drawSlice2D($("c-exp-t1"), sT1.data, sT1.w, sT1.h, "gray", 0, 255, zoomOn);
  drawSlice2D($("c-exp-pr"), sPR.data, sPR.w, sPR.h, "gray", lo, hi, zoomOn);
  drawSlice2D($("c-exp-gt"), sGT.data, sGT.w, sGT.h, "gray", lo, hi, zoomOn);
  drawSlice2D($("c-exp-err"), err, sGT.w, sGT.h, "err", -120, 120, zoomOn);

  const hMae = headN ? (headSum / headN).toFixed(1) : "0.0";
  const bMae = brN ? (brSum / brN).toFixed(1) : "0.0";
  $("exp-metrics").innerHTML =
    `<strong>${item.title}</strong> (<code>locked_test</code>) · <strong>${plane} ${idx + 1}/${axisN}</strong> · ` +
    `Window <code>[${lo}, ${hi}] HU</code> · Slice Head MAE: <strong>${hMae} HU</strong> · Slice Brain MAE: <strong>${bMae} HU</strong>`;
}

/* ── Wire Up Events ── */
const dz = $("dropzone");
const fi = $("file-input");
$("btn-choose").addEventListener("click", () => fi.click());
fi.addEventListener("change", (e) => {
  if (e.target.files[0]) e.target.files[0].arrayBuffer().then((b) => loadNiftiArrayBuffer(b, e.target.files[0].name));
});
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("drag");
  const f = e.dataTransfer.files[0];
  if (f) f.arrayBuffer().then((b) => loadNiftiArrayBuffer(b, f.name));
});

$("btn-try-sample").addEventListener("click", async () => {
  try {
    setLiveProgress(10, "Loading built-in locked-test T1w MRI…");
    const resp = await fetch("web_samples/sample_locked_test_t1.nii.gz");
    if (!resp.ok) throw new Error("Sample NIfTI not found");
    await loadNiftiArrayBuffer(await resp.arrayBuffer(), "sample_locked_test_t1.nii.gz");
    await runLiveInference();
  } catch (e) {
    setLiveProgress(0, `Error: ${e.message}`);
  }
});

$("btn-run-live").addEventListener("click", runLiveInference);
$("btn-download-nii").addEventListener("click", downloadLiveNifti);

document.querySelectorAll(".chip").forEach((ch) => {
  ch.addEventListener("click", () => {
    document.querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    ch.classList.add("active");
    $("live-lo").value = ch.dataset.lo;
    $("live-hi").value = ch.dataset.hi;
    renderLiveTriplanar();
  });
});
for (const id of ["live-ax", "live-co", "live-sa", "live-lo", "live-hi"]) {
  $(id).addEventListener("input", renderLiveTriplanar);
}
for (const id of ["exp-case", "exp-model", "exp-plane", "exp-preset", "exp-slice", "exp-zoom"]) {
  $(id).addEventListener("input", renderExplorer);
  $(id).addEventListener("change", renderExplorer);
}

detectCapabilities();

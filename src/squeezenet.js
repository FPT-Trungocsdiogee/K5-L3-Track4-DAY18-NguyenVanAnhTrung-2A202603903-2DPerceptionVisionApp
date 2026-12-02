import fs from "fs";
import path from "path";
import zlib from "zlib";
import { fileURLToPath } from "url";
import h5wasm from "h5wasm/node";
import sharp from "sharp";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_MODEL_DIR = path.resolve(__dirname, "..", "matlab_model", "SqueezeNet_Results");

const POOLS = [
  { name: "pool1", stride: 2, pad: [0, 0, 0, 0], fires: [2, 3] },
  { name: "pool3", stride: 2, pad: [0, 1, 0, 1], fires: [4, 5] },
  { name: "pool5", stride: 2, pad: [0, 1, 0, 1], fires: [6, 7, 8, 9] },
];

function readChar(ds) {
  const arr = ds.value;
  let out = "";
  for (let i = 0; i < arr.length; i++) {
    out += String.fromCharCode(arr[i]);
  }
  return out;
}

function readClassNamesFromMat(matPath) {
  // Parse MATLAB v5 compressed MAT-file for Class_Info.mat
  const buf = fs.readFileSync(matPath);
  let pos = 128;
  while (pos + 8 <= buf.length) {
    const type = buf.readUInt32LE(pos);
    const bytes = buf.readUInt32LE(pos + 4);
    if (type === 15 && pos + 8 + bytes <= buf.length) {
      const raw = zlib.inflateSync(buf.subarray(pos + 8, pos + 8 + bytes));
      // Extract single-character or short class names stored in the MCOS string payload
      const text = raw.toString("latin1");
      const matches = text.match(/\x00([0-9])\x00/g);
      if (matches && matches.length >= 10) {
        // Fallback check: ensure 0-9 appear in order
        const found = [];
        for (const m of matches) {
          const ch = m[1];
          if (!found.includes(ch)) found.push(ch);
        }
        if (found.length === 10) return found;
      }
    }
    if (bytes === 0 || bytes > buf.length) break;
    pos += 8 + Math.ceil(bytes / 8) * 8;
  }
  return ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
}

export class SqueezeNet {
  constructor() {
    this.classNames = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
    this.inputSize = [227, 227, 3]; // [H, W, C]
    this.mean = new Float32Array(3);
    this.convs = new Map();
    this.ready = false;
  }

  async init(modelDir = DEFAULT_MODEL_DIR) {
    const classInfoPath = path.join(modelDir, "Class_Info.mat");
    const weightsPath = path.join(modelDir, "SqueezeNet_Backup.mat");

    if (!fs.existsSync(weightsPath)) {
      throw new Error(`Missing model weights file: ${weightsPath}`);
    }
    if (fs.existsSync(classInfoPath)) {
      this.classNames = readClassNamesFromMat(classInfoPath);
    }

    await h5wasm.ready;
    const f = new h5wasm.File(weightsPath, "r");
    try {
      const trainedNet = f.get("trainedNet");
      if (!trainedNet) {
        throw new Error(`${weightsPath} does not contain trainedNet`);
      }

      const refs = f.get("#refs#");
      const layers = new Map();
      for (const k of refs.keys()) {
        const g = refs.get(k);
        if (g && typeof g.keys === "function" && g.keys().includes("Name")) {
          layers.set(readChar(g.get("Name")), g);
        }
      }

      const dataLayer = layers.get("data");
      if (!dataLayer) throw new Error("Missing 'data' layer in SqueezeNet_Backup.mat");
      const inputSizeArr = dataLayer.get("InputSize").value;
      this.inputSize = [
        Number(inputSizeArr[0]),
        Number(inputSizeArr[1]),
        Number(inputSizeArr[2]),
      ];

      const norm = dataLayer.get("Normalization");
      const normType = readChar(norm.get("Type"));
      if (normType !== "zerocenter") {
        throw new Error(`Unsupported normalization type: ${normType}`);
      }
      const avg = norm.get("AverageImage").value;
      this.mean = new Float32Array([avg[0], avg[1], avg[2]]);

      for (const [name, g] of layers.entries()) {
        const keys = g.keys();
        if (keys.includes("Weights") && keys.includes("Bias")) {
          const wDs = g.get("Weights").get("Value");
          const bDs = g.get("Bias").get("Value");
          const [cout, cin, kw, kh] = wDs.shape;
          const rawW = wDs.value;

          // Transpose [Cout, Cin, W, H] -> [Cout, Cin, H, W] (matches MATLAB -> Python transpose(0,1,3,2))
          const w = new Float32Array(cout * cin * kh * kw);
          for (let oc = 0; oc < cout; oc++) {
            const ocBase = oc * cin * kw * kh;
            for (let ic = 0; ic < cin; ic++) {
              const icBase = ocBase + ic * kw * kh;
              for (let ky = 0; ky < kh; ky++) {
                for (let kx = 0; kx < kw; kx++) {
                  // rawW index: [oc, ic, kx, ky]
                  const srcIdx = icBase + kx * kh + ky;
                  // dst index: [oc, ic, ky, kx]
                  const dstIdx = icBase + ky * kw + kx;
                  w[dstIdx] = rawW[srcIdx];
                }
              }
            }
          }

          const rawB = bDs.value;
          const b = new Float32Array(cout);
          for (let oc = 0; oc < cout; oc++) b[oc] = rawB[oc];

          const strideVal = g.get("Stride").value;
          const stride = Number(strideVal[0]);
          const padVal = g.get("PaddingSize").value;
          const pad = [
            Number(padVal[0]),
            Number(padVal[1]),
            Number(padVal[2]),
            Number(padVal[3]),
          ];

          this.convs.set(name, { w, b, cout, cin, kh, kw, stride, pad });
        }
      }

      const conv10 = this.convs.get("conv10");
      if (!conv10 || conv10.cout !== this.classNames.length) {
        throw new Error(
          `conv10 outputs (${conv10?.cout}) do not match class count (${this.classNames.length})`
        );
      }
      this.ready = true;
    } finally {
      f.close();
    }
  }

  _conv(input, h, w, name, relu = true) {
    const { w: weights, b, cout, cin, kh, kw, stride, pad } = this.convs.get(name);
    const [pt, pb, pl, pr] = pad;
    const ph = h + pt + pb;
    const pw = w + pl + pr;

    const oh = Math.floor((ph - kh) / stride) + 1;
    const ow = Math.floor((pw - kw) / stride) + 1;
    const out = new Float32Array(cout * oh * ow);
    const outPlane = oh * ow;
    const inPlane = h * w;

    // Fast path for 1x1 conv with stride 1 and no padding
    if (kh === 1 && kw === 1 && stride === 1 && pt === 0 && pb === 0 && pl === 0 && pr === 0) {
      for (let oc = 0; oc < cout; oc++) {
        const bias = b[oc];
        const outOffset = oc * outPlane;
        out.fill(bias, outOffset, outOffset + outPlane);
        const wOffset = oc * cin;
        for (let ic = 0; ic < cin; ic++) {
          const wVal = weights[wOffset + ic];
          if (wVal === 0) continue;
          const inOffset = ic * inPlane;
          for (let i = 0; i < outPlane; i++) {
            out[outOffset + i] += wVal * input[inOffset + i];
          }
        }
        if (relu) {
          for (let i = 0; i < outPlane; i++) {
            if (out[outOffset + i] < 0) out[outOffset + i] = 0;
          }
        }
      }
      return { data: out, c: cout, h: oh, w: ow };
    }

    // Pre-pad input into [cin, ph, pw]
    let padded = input;
    if (pt || pb || pl || pr) {
      const pPlane = ph * pw;
      padded = new Float32Array(cin * pPlane);
      for (let ic = 0; ic < cin; ic++) {
        const srcBase = ic * inPlane;
        const dstBase = ic * pPlane;
        for (let y = 0; y < h; y++) {
          const srcRow = srcBase + y * w;
          const dstRow = dstBase + (y + pt) * pw + pl;
          padded.set(input.subarray(srcRow, srcRow + w), dstRow);
        }
      }
    }
    const pPlane = ph * pw;

    // Fast path for 3x3 conv with stride 1 (fire*-expand3x3)
    if (kh === 3 && kw === 3 && stride === 1) {
      for (let oc = 0; oc < cout; oc++) {
        const bias = b[oc];
        const outBase = oc * outPlane;
        out.fill(bias, outBase, outBase + outPlane);
        const wOcBase = oc * cin * 9;

        for (let ic = 0; ic < cin; ic++) {
          const inBase = ic * pPlane;
          const wi = wOcBase + ic * 9;
          const w0 = weights[wi],     w1 = weights[wi + 1], w2 = weights[wi + 2];
          const w3 = weights[wi + 3], w4 = weights[wi + 4], w5 = weights[wi + 5];
          const w6 = weights[wi + 6], w7 = weights[wi + 7], w8 = weights[wi + 8];

          for (let oy = 0; oy < oh; oy++) {
            const r0 = inBase + oy * pw;
            const r1 = r0 + pw;
            const r2 = r1 + pw;
            const outRow = outBase + oy * ow;
            for (let ox = 0; ox < ow; ox++) {
              out[outRow + ox] +=
                w0 * padded[r0 + ox] + w1 * padded[r0 + ox + 1] + w2 * padded[r0 + ox + 2] +
                w3 * padded[r1 + ox] + w4 * padded[r1 + ox + 1] + w5 * padded[r1 + ox + 2] +
                w6 * padded[r2 + ox] + w7 * padded[r2 + ox + 1] + w8 * padded[r2 + ox + 2];
            }
          }
        }

        if (relu) {
          for (let i = 0; i < outPlane; i++) {
            if (out[outBase + i] < 0) out[outBase + i] = 0;
          }
        }
      }
      return { data: out, c: cout, h: oh, w: ow };
    }

    // General conv2d on padded buffer (e.g. conv1 3x3 stride 2)
    for (let oc = 0; oc < cout; oc++) {
      const bias = b[oc];
      const outBase = oc * outPlane;
      out.fill(bias, outBase, outBase + outPlane);
      const wOcBase = oc * cin * kh * kw;

      for (let ic = 0; ic < cin; ic++) {
        const inBase = ic * pPlane;
        const wIcBase = wOcBase + ic * kh * kw;

        for (let ky = 0; ky < kh; ky++) {
          for (let kx = 0; kx < kw; kx++) {
            const wVal = weights[wIcBase + ky * kw + kx];
            if (wVal === 0) continue;

            for (let oy = 0; oy < oh; oy++) {
              const inRow = inBase + (oy * stride + ky) * pw + kx;
              const outRow = outBase + oy * ow;
              for (let ox = 0; ox < ow; ox++) {
                out[outRow + ox] += wVal * padded[inRow + ox * stride];
              }
            }
          }
        }
      }

      if (relu) {
        for (let i = 0; i < outPlane; i++) {
          if (out[outBase + i] < 0) out[outBase + i] = 0;
        }
      }
    }

    return { data: out, c: cout, h: oh, w: ow };
  }

  _maxpool(input, c, h, w, stride, pad, size = 3) {
    const [pt, pb, pl, pr] = pad;
    const ph = h + pt + pb;
    const pw = w + pl + pr;
    const oh = Math.floor((ph - size) / stride) + 1;
    const ow = Math.floor((pw - size) / stride) + 1;
    const out = new Float32Array(c * oh * ow);
    const inPlane = h * w;
    const outPlane = oh * ow;

    for (let ch = 0; ch < c; ch++) {
      const inBase = ch * inPlane;
      const outBase = ch * outPlane;
      for (let oy = 0; oy < oh; oy++) {
        const yStart = oy * stride - pt;
        for (let ox = 0; ox < ow; ox++) {
          const xStart = ox * stride - pl;
          let maxVal = -Infinity;
          for (let ky = 0; ky < size; ky++) {
            const iy = yStart + ky;
            if (iy < 0 || iy >= h) continue;
            const rowBase = inBase + iy * w;
            for (let kx = 0; kx < size; kx++) {
              const ix = xStart + kx;
              if (ix < 0 || ix >= w) continue;
              const v = input[rowBase + ix];
              if (v > maxVal) maxVal = v;
            }
          }
          out[outBase + oy * ow + ox] = maxVal;
        }
      }
    }
    return { data: out, c, h: oh, w: ow };
  }

  _fire(input, c, h, w, idx) {
    const sq = this._conv(input, h, w, `fire${idx}-squeeze1x1`, true);
    const e1 = this._conv(sq.data, sq.h, sq.w, `fire${idx}-expand1x1`, true);
    const e3 = this._conv(sq.data, sq.h, sq.w, `fire${idx}-expand3x3`, true);

    const out = new Float32Array(e1.data.length + e3.data.length);
    out.set(e1.data, 0);
    out.set(e3.data, e1.data.length);
    return { data: out, c: e1.c + e3.c, h: e1.h, w: e1.w };
  }

  async preprocessImageBuffer(imageBuffer) {
    const [th, tw] = this.inputSize;
    const { data } = await sharp(imageBuffer)
      .rotate()
      .removeAlpha()
      .toColorspace("srgb")
      .resize(tw, th, { fit: "fill", kernel: sharp.kernel.linear })
      .raw()
      .toBuffer({ resolveWithObject: true });

    const plane = th * tw;
    const tensor = new Float32Array(3 * plane);
    const m0 = this.mean[0];
    const m1 = this.mean[1];
    const m2 = this.mean[2];

    for (let i = 0; i < plane; i++) {
      const p = i * 3;
      tensor[i] = data[p] - m0;
      tensor[plane + i] = data[p + 1] - m1;
      tensor[2 * plane + i] = data[p + 2] - m2;
    }
    return { data: tensor, c: 3, h: th, w: tw };
  }

  forward(tensor) {
    let cur = this._conv(tensor.data, tensor.h, tensor.w, "conv1", true);
    for (const pool of POOLS) {
      cur = this._maxpool(cur.data, cur.c, cur.h, cur.w, pool.stride, pool.pad, 3);
      for (const fi of pool.fires) {
        cur = this._fire(cur.data, cur.c, cur.h, cur.w, fi);
      }
    }
    cur = this._conv(cur.data, cur.h, cur.w, "conv10", true);

    // Global average pooling
    const plane = cur.h * cur.w;
    const logits = new Float32Array(cur.c);
    let maxLogit = -Infinity;
    for (let ch = 0; ch < cur.c; ch++) {
      let sum = 0;
      const base = ch * plane;
      for (let i = 0; i < plane; i++) sum += cur.data[base + i];
      const avg = sum / plane;
      logits[ch] = avg;
      if (avg > maxLogit) maxLogit = avg;
    }

    // Softmax
    const probs = new Float32Array(cur.c);
    let sumExp = 0;
    for (let ch = 0; ch < cur.c; ch++) {
      const e = Math.exp(logits[ch] - maxLogit);
      probs[ch] = e;
      sumExp += e;
    }
    for (let ch = 0; ch < cur.c; ch++) {
      probs[ch] /= sumExp;
    }
    return probs;
  }

  async predict(imageBuffer) {
    if (!this.ready) throw new Error("SqueezeNet model not initialized");
    const tensor = await this.preprocessImageBuffer(imageBuffer);
    const probs = this.forward(tensor);

    let bestIdx = 0;
    let bestProb = -1;
    const probabilities = {};
    for (let i = 0; i < this.classNames.length; i++) {
      const p = Number(probs[i]);
      probabilities[this.classNames[i]] = p;
      if (p > bestProb) {
        bestProb = p;
        bestIdx = i;
      }
    }

    return {
      label: this.classNames[bestIdx],
      confidence: bestProb,
      probabilities,
    };
  }
}

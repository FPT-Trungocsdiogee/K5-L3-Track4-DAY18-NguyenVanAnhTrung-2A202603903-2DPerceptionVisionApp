import "dotenv/config";
import express from "express";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";
import { SqueezeNet } from "./src/squeezenet.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";
const CONF_THRESHOLD = Number.isFinite(Number(process.env.CONF_THRESHOLD))
  ? Number(process.env.CONF_THRESHOLD)
  : 0.5;
const STABLE_FRAMES = Number.isFinite(Number(process.env.STABLE_FRAMES)) && Number(process.env.STABLE_FRAMES) >= 1
  ? Math.floor(Number(process.env.STABLE_FRAMES))
  : 5;
const GEMINI_MODEL = "gemini-4-hydrogen";

const model = new SqueezeNet();
await model.init();

function parseBase64Image(dataUrl) {
  if (typeof dataUrl !== "string" || !dataUrl.trim()) {
    throw new Error("Thiếu dữ liệu ảnh.");
  }
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (match) {
    return {
      mimeType: match[1],
      base64Data: match[2],
      buffer: Buffer.from(match[2], "base64"),
    };
  }
  return {
    mimeType: "image/jpeg",
    base64Data: dataUrl,
    buffer: Buffer.from(dataUrl, "base64"),
  };
}

const app = express();
app.use(express.json({ limit: "10mb" }));

app.get("/api/config", (_req, res) => {
  res.json({
    confThreshold: CONF_THRESHOLD,
    stableFrames: STABLE_FRAMES,
    classNames: model.classNames,
    inputSize: model.inputSize,
  });
});

app.get("/api/samples", (_req, res) => {
  const errDir = path.join(__dirname, "docs", "errors");
  if (!fs.existsSync(errDir)) {
    return res.json({ samples: [] });
  }
  const files = fs
    .readdirSync(errDir)
    .filter((f) => /\.(jpe?g|png|webp)$/i.test(f))
    .sort()
    .map((name) => ({
      name,
      url: `/docs/errors/${encodeURIComponent(name)}`,
    }));
  res.json({ samples: files });
});

app.post("/api/predict", async (req, res) => {
  try {
    const { buffer } = parseBase64Image(req.body?.image);
    const t0 = performance.now();
    const result = await model.predict(buffer);
    const inferenceMs = Math.round(performance.now() - t0);
    res.json({ ...result, inferenceMs });
  } catch (err) {
    res.status(400).json({ error: err?.message || "Không thể xử lý ảnh." });
  }
});

app.post("/api/gemini", async (req, res) => {
  try {
    const { mimeType, base64Data, buffer } = parseBase64Image(req.body?.image);
    const key = process.env.GEMINI_API_KEY;
    if (!key) {
      return res.status(400).json({
        error: "Chưa đặt GEMINI_API_KEY trong Settings > Secrets.",
      });
    }

    const pred = await model.predict(buffer);
    const prompt =
      "This photo shows one hand signing a digit 0-9 in American Sign Language. " +
      `A small classifier predicted '${pred.label}' with probability ${pred.confidence.toFixed(2)}. ` +
      "Which digit is it? Answer with the digit first, then one short sentence " +
      "on the finger shape. Say 'unclear' if no hand sign is visible.";

    const ai = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });

    const response = await ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: {
        parts: [
          {
            inlineData: {
              mimeType,
              data: base64Data,
            },
          },
          { text: prompt },
        ],
      },
    });

    res.json({
      text: response.text || "Không nhận được phản hồi từ Gemini.",
      modelLabel: pred.label,
      modelConfidence: pred.confidence,
    });
  } catch (err) {
    const status = typeof err?.status === "number" ? err.status : 502;
    res.status(status).json({
      error: `Gemini lỗi: ${err?.message || String(err)}`,
    });
  }
});

app.use("/docs/errors", express.static(path.join(__dirname, "docs", "errors")));
app.use(express.static(path.join(__dirname, "public")));

app.listen(PORT, HOST, () => {
  console.log(`ASL digit app running at http://${HOST}:${PORT}`);
});

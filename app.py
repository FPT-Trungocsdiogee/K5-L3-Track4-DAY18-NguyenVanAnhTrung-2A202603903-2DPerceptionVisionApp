"""ASL digit app: reads hand signs 0-9 with the MATLAB-trained SqueezeNet.

The model runs in NumPy from matlab_model/SqueezeNet_Results (see
squeezenet_numpy.py). Gemini (API key from Google AI Studio) is optional:
it gives a second opinion on a single photo.

Run from the repo root:
  python app.py                 # web app (Gradio): photo + continuous webcam
  python app.py --webcam        # OpenCV window, reads the camera continuously
  python app.py --image a.jpg   # predict one image in the terminal

Settings (env vars or .env):
  GEMINI_API_KEY   key from https://aistudio.google.com/apikey (optional)
  GEMINI_MODEL     default gemini-flash-latest
  CONF_THRESHOLD   min probability to accept a digit, default 0.5
  STABLE_FRAMES    same digit on N frames in a row before showing it, default 5
"""
from __future__ import annotations

import argparse
import os
from collections import deque

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from squeezenet_numpy import SqueezeNet

load_dotenv()
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))
STABLE_FRAMES = int(os.getenv("STABLE_FRAMES", "5"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

MODEL = SqueezeNet()


class Stabilizer:
    """Shows a digit only after the same confident prediction on N frames in a row."""

    def __init__(self, n=STABLE_FRAMES, threshold=CONF_THRESHOLD):
        self.recent = deque(maxlen=n)
        self.threshold = threshold
        self.shown = None

    def update(self, label: str, conf: float) -> str | None:
        self.recent.append(label if conf >= self.threshold else None)
        if len(self.recent) == self.recent.maxlen and len(set(self.recent)) == 1:
            self.shown = self.recent[0]      # None too: hand left or unsure
        return self.shown


def predict_dict(image) -> dict[str, float]:
    _, _, probs = MODEL.predict(image)
    return {name: float(p) for name, p in zip(MODEL.class_names, probs)}


def ask_gemini(image) -> str:
    if image is None:
        return "Chưa có ảnh."
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return "Chưa đặt GEMINI_API_KEY (lấy tại https://aistudio.google.com/apikey)."
    from google import genai

    label, conf, _ = MODEL.predict(image)
    prompt = (
        "This photo shows one hand signing a digit 0-9 in American Sign Language. "
        f"A small classifier predicted '{label}' with probability {conf:.2f}. "
        "Which digit is it? Answer with the digit first, then one short sentence "
        "on the finger shape. Say 'unclear' if no hand sign is visible."
    )
    try:
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=GEMINI_MODEL, contents=[prompt, Image.fromarray(np.asarray(image))])
        return resp.text
    except Exception as err:  # network / quota / bad key: keep the app running
        return f"Gemini lỗi: {err}"


# ---------------- Gradio web app ----------------
def build_ui():
    import gradio as gr

    def stream_frame(frame, stab):
        if frame is None:
            return None, "—", stab
        stab = stab or Stabilizer()
        label, conf, probs = MODEL.predict(frame)
        shown = stab.update(label, conf)
        text = f"## Số: {shown}" if shown is not None else "## Số: … (đang chờ ổn định)"
        top = {n: float(p) for n, p in zip(MODEL.class_names, probs)}
        return top, text, stab

    with gr.Blocks(title="Đọc số ngôn ngữ kí hiệu") as demo:
        gr.Markdown(
            "# Đọc số ngôn ngữ kí hiệu (0–9)\n"
            f"SqueezeNet train bằng MATLAB, chạy bằng NumPy. Chỉ hiện số khi xác suất ≥ "
            f"{CONF_THRESHOLD:.2f} trên {STABLE_FRAMES} khung hình liên tiếp.")
        with gr.Tab("Webcam liên tục"):
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
                with gr.Column():
                    shown = gr.Markdown("## Số: —")
                    live = gr.Label(num_top_classes=3, label="Khung hình hiện tại")
            state = gr.State(None)
            cam.stream(stream_frame, [cam, state], [live, shown, state],
                       stream_every=0.2, time_limit=600)
        with gr.Tab("Ảnh"):
            with gr.Row():
                img = gr.Image(sources=["upload", "webcam"], type="numpy", label="Ảnh bàn tay")
                with gr.Column():
                    out = gr.Label(num_top_classes=3, label="Dự đoán của model")
                    gem_btn = gr.Button("Hỏi Gemini (tuỳ chọn)")
                    gem_out = gr.Markdown()
            img.change(lambda x: predict_dict(x) if x is not None else None, img, out)
            gem_btn.click(ask_gemini, img, gem_out)
    return demo


# ---------------- OpenCV continuous webcam ----------------
def run_webcam(camera: int):
    import cv2

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}")
    stab = Stabilizer()
    print("Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        label, conf, _ = MODEL.predict(rgb)
        shown = stab.update(label, conf)
        cv2.putText(frame, f"frame: {label} ({conf:.2f})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.putText(frame, f"DIGIT: {shown if shown is not None else '-'}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
        cv2.imshow("ASL digits", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="predict one image and exit")
    ap.add_argument("--webcam", action="store_true", help="OpenCV window with continuous reading")
    ap.add_argument("--camera", type=int, default=0, help="camera index for --webcam")
    ap.add_argument("--share", action="store_true", help="public Gradio link (e.g. from Colab)")
    args = ap.parse_args()

    if args.image:
        label, conf, _ = MODEL.predict(Image.open(args.image))
        print(f"{args.image}: {label} ({conf:.3f})")
    elif args.webcam:
        run_webcam(args.camera)
    else:
        build_ui().launch(share=args.share)


if __name__ == "__main__":
    main()

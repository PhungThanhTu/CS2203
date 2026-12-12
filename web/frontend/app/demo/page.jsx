"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Nav from "../../components/Nav";
import Bars from "../../components/Bars";
import Tex from "../../components/Tex";
import ModelPicker from "../../components/ModelPicker";
import { jget, upload, imgUrl } from "../../lib/api";

export default function DemoPage() {
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("adacm-4000");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  useEffect(() => {
    jget("/api/models").then(setModels).catch(() => {});
  }, []);

  const pick = useCallback((f) => {
    if (!f) return;
    setFile(f);
    setResult(null);
    setError("");
    const url = URL.createObjectURL(f);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return url;
    });
  }, []);

  // Ctrl+V anywhere on the page takes an image from the clipboard.
  useEffect(() => {
    const onPaste = (event) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i];
        if (item.kind === "file" && item.type.startsWith("image/")) {
          const pasted = item.getAsFile();
          if (pasted) {
            event.preventDefault();
            pick(pasted);
          }
          return;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [pick]);

  async function infer() {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const form = new FormData();
      form.append("model", model);
      form.append("file", file, file.name);
      const payload = await upload("/api/demo", form);
      setResult(payload);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const p = result?.prediction;

  return (
    <>
      <Nav />
      <main className="wrap">
        <h1>Demo</h1>
        <p className="lede">
          Upload a face and run any of the trained models. The result lists all
          seven classes, highest probability first. For Ada-CM it also shows
          whether the winning class would clear its acceptance margin — the same
          rule the method uses to accept pseudo-labels during training.
        </p>

        <div className="card">
          <div className="row">
            <ModelPicker
              models={models}
              value={model}
              onChange={(m) => {
                setModel(m);
                setResult(null);
              }}
              style={{ minWidth: 360 }}
            />
            <div className="spacer" />
            <div className="mono" style={{ color: "var(--muted)" }}>
              {models.find((m) => m.id === model)?.name || ""}
            </div>
          </div>
        </div>

        <div className="row" style={{ marginTop: 16, alignItems: "stretch" }}>
          <div style={{ flex: 1, minWidth: 300 }}>
            <div
              className={`dropzone${over ? " over" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setOver(true);
              }}
              onDragLeave={() => setOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setOver(false);
                pick(e.dataTransfer.files?.[0]);
              }}
              onClick={() => inputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
              }}
            >
              {preview ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img className="preview" src={preview} alt="upload preview" />
              ) : (
                <div>
                  <strong>Drop a face image</strong>
                  <div style={{ marginTop: 6 }}>
                    click to choose a file, or press <kbd>Ctrl</kbd>+
                    <kbd>V</kbd> to paste one
                  </div>
                </div>
              )}
              <input
                ref={inputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                hidden
                onChange={(e) => pick(e.target.files?.[0])}
              />
            </div>

            <div className="row" style={{ marginTop: 12 }}>
              <button
                className="primary"
                onClick={infer}
                disabled={!file || busy}
              >
                {busy ? "Running…" : "Inference"}
              </button>
              {file ? (
                <button
                  className="ghost"
                  onClick={() => {
                    setFile(null);
                    setResult(null);
                    setError("");
                    setPreview((old) => {
                      if (old) URL.revokeObjectURL(old);
                      return "";
                    });
                  }}
                >
                  Clear
                </button>
              ) : null}
              {file ? (
                <span style={{ color: "var(--muted)", fontSize: 13 }}>
                  {file.name}
                </span>
              ) : null}
            </div>
            {error ? <p className="err">{error}</p> : null}
          </div>

          <div className="card" style={{ flex: 1, minWidth: 320 }}>
            {!result ? (
              <p style={{ color: "var(--muted)", margin: 0 }}>
                The prediction appears here. Nothing is stored: the image is
                scored and the response is sent straight back.
              </p>
            ) : (
              <>
                <div className="big">{p.label}</div>
                <div style={{ color: "var(--muted)", marginBottom: 12 }}>
                  confidence {p.confidence.toFixed(3)}
                  {p.threshold != null ? (
                    <>
                      {" "}· class margin <Tex tex="T_c" fallback="T_c" />{" "}
                      {p.threshold.toFixed(3)}
                    </>
                  ) : null}
                </div>
                {p.accepted != null ? (
                  <span className={`pill ${p.accepted ? "ok" : "warn"}`}>
                    {p.accepted
                      ? "above the margin — would be accepted as a pseudo-label"
                      : "below the margin — would be rejected"}
                  </span>
                ) : (
                  <span className="pill unlabeled">
                    {result.model.family} · no acceptance rule
                  </span>
                )}

                <h4 style={{ margin: "18px 0 8px", fontSize: 14 }}>
                  What the model sees
                </h4>
                <div className="imgrow" style={{ marginBottom: 4 }}>
                  <div className="imgbox">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={imgUrl(result.input)} alt="model input" />
                    <div className="cap">
                      {result.face?.detected
                        ? `face detected (score ${result.face.score.toFixed(2)}) → 1:1 crop → 224 px → ImageNet normalisation`
                        : "no face found → 256 px shorter side → 224 centre crop → ImageNet normalisation"}
                    </div>
                  </div>
                </div>

                <h4 style={{ margin: "18px 0 8px", fontSize: 14 }}>
                  All classes, highest probability first
                </h4>
                <Bars items={result.top} highlight={p.label} />
              </>
            )}
          </div>
        </div>

        <p style={{ color: "var(--muted)", fontSize: 13, marginTop: 18 }}>
          Uploads go through OpenCV YuNet: the largest face is cropped to a 1:1
          square, resized to 224 × 224 and normalised with the ImageNet
          statistics (mean 0.485 / 0.456 / 0.406, std 0.229 / 0.224 / 0.225).
          When no face is found the image falls back to a 256 px shorter side
          and a 224 centre crop. The Ada-CM and supervised checkpoints are
          downloaded from Hugging Face.
        </p>
      </main>
    </>
  );
}

"use client";

import { useCallback, useEffect, useState } from "react";
import Nav from "../../components/Nav";
import Modal from "../../components/Modal";
import Bars from "../../components/Bars";
import Tex from "../../components/Tex";
import ModelPicker from "../../components/ModelPicker";
import { jget, jpost, imgUrl } from "../../lib/api";

const PAGE = 20;

export default function TestPage() {
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("adacm-4000");
  const [gold, setGold] = useState(-1);
  const [page, setPage] = useState(0);
  const [data, setData] = useState(null);
  const [summary, setSummary] = useState(null);
  const [error, setError] = useState("");
  const [detail, setDetail] = useState(null);

  useEffect(() => {
    jget("/api/models").then(setModels).catch(() => {});
  }, []);

  useEffect(() => {
    setPage(0);
    setData(null);
    setSummary(null);
    jget(`/api/test/summary?model=${encodeURIComponent(model)}`)
      .then(setSummary)
      .catch(() => {});
  }, [model]);

  useEffect(() => {
    setPage(0);
  }, [gold]);

  useEffect(() => {
    let live = true;
    setError("");
    const params = new URLSearchParams({
      model,
      offset: String(page * PAGE),
      limit: String(PAGE),
      label: String(gold),
    });
    jget(`/api/test/samples?${params}`)
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [model, page, gold]);

  const explain = useCallback(
    async (row) => {
      setDetail({ row, payload: null, error: "" });
      try {
        const payload = await jpost("/api/test/explain", {
          model,
          idx: row.idx,
        });
        setDetail({ row, payload });
      } catch (e) {
        setDetail({ row, payload: null, error: e.message });
      }
    },
    [model]
  );

  const m = summary?.metrics || {};
  const pages = data ? Math.ceil(data.total / PAGE) : 0;

  return (
    <>
      <Nav />
      <main className="wrap">
        <h1>Test</h1>
        <p className="lede">
          The 3,068 RAF-DB test images, with the gold label next to the label the
          selected model predicts. Open <em>Explain</em> for the full seven-class
          distribution and, for Ada-CM, whether the winner clears that class
          margin.
        </p>

        <div className="card">
          <div className="row">
            <ModelPicker
              models={models}
              value={model}
              onChange={setModel}
              style={{ minWidth: 360 }}
            />
            <label className="field">
              Gold class
              <select
                value={gold}
                onChange={(e) => setGold(Number(e.target.value))}
              >
                <option value={-1}>All classes</option>
                {(summary?.classes || []).map((c, i) => (
                  <option key={c} value={i}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            <div className="spacer" />
            <div className="mono" style={{ color: "var(--muted)" }}>
              {summary ? summary.name : ""}
            </div>
          </div>
        </div>

        {summary ? (
          <div className="metrics">
            <div className="metric">
              <div className="k">Test accuracy</div>
              <div className="v">{m.accuracy?.toFixed(2)}%</div>
            </div>
            <div className="metric">
              <div className="k">Macro F1</div>
              <div className="v">{m.macro_f1?.toFixed(2)}%</div>
            </div>
            <div className="metric">
              <div className="k">ECE (10 bins)</div>
              <div className="v">{m.ece_10bin?.toFixed(3)}</div>
            </div>
            <div className="metric">
              <div className="k">Mean confidence</div>
              <div className="v">
                {m.mean_conf_correct?.toFixed(2)}
                <span style={{ fontSize: 13, color: "var(--muted)" }}>
                  {" "}
                  / {m.mean_conf_wrong?.toFixed(2)}
                </span>
              </div>
            </div>
          </div>
        ) : null}

        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <table className="grid">
            <thead>
              <tr>
                <th style={{ width: 64 }}>Image</th>
                <th>File</th>
                <th style={{ width: 120 }}>Gold</th>
                <th style={{ width: 130 }}>Predicted</th>
                <th style={{ width: 100 }}>Conf.</th>
                <th style={{ width: 80 }} />
                <th style={{ width: 100 }} />
              </tr>
            </thead>
            <tbody>
              {(data?.rows || []).map((r) => (
                <tr key={r.idx}>
                  <td>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img className="thumb" src={imgUrl(r.thumb)} alt={r.path} />
                  </td>
                  <td className="mono">{r.path}</td>
                  <td>{r.gold}</td>
                  <td>{r.pred}</td>
                  <td className="num">{r.confidence.toFixed(3)}</td>
                  <td>
                    <span className={`pill ${r.correct ? "ok" : "bad"}`}>
                      {r.correct ? "correct" : "wrong"}
                    </span>
                  </td>
                  <td>
                    <button className="ghost" onClick={() => explain(r)}>
                      Explain
                    </button>
                  </td>
                </tr>
              ))}
              {!data && !error ? (
                <tr>
                  <td colSpan={7} className="center">
                    Scoring these 20 images…
                  </td>
                </tr>
              ) : null}
              {error ? (
                <tr>
                  <td colSpan={7} className="center err">
                    {error}
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>

        <div className="pager">
          <span>
            {data
              ? `${data.total.toLocaleString()} images · page ${page + 1} of ${Math.max(pages, 1)}`
              : ""}
          </span>
          <button
            className="ghost"
            disabled={page === 0}
            onClick={() => setPage((p) => Math.max(0, p - 1))}
          >
            Previous
          </button>
          <button
            className="ghost"
            disabled={page + 1 >= pages}
            onClick={() => setPage((p) => p + 1)}
          >
            Next
          </button>
        </div>
      </main>

      {detail ? (
        <Modal title="Prediction detail" onClose={() => setDetail(null)}>
          {!detail.payload && !detail.error ? (
            <p className="center">Scoring the image…</p>
          ) : null}
          {detail.error ? <p className="err">{detail.error}</p> : null}
          {detail.payload ? (
            <TestDetail row={detail.row} payload={detail.payload} />
          ) : null}
        </Modal>
      ) : null}
    </>
  );
}

function TestDetail({ row, payload }) {
  const p = payload.prediction;
  return (
    <>
      <div className="imgrow" style={{ marginBottom: 16 }}>
        <div className="imgbox">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={imgUrl(row.thumb)} alt={row.path} />
          <div className="cap mono">{row.path}</div>
        </div>
        <div style={{ flex: 1, minWidth: 240 }}>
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
          <div className="row" style={{ gap: 8 }}>
            <span className={`pill ${payload.sample?.correct ? "ok" : "bad"}`}>
              gold: {payload.sample?.gold}
            </span>
            {p.accepted != null ? (
              <span className={`pill ${p.accepted ? "ok" : "warn"}`}>
                {p.accepted
                  ? "would be accepted as a pseudo-label"
                  : "would be rejected (below margin)"}
              </span>
            ) : (
              <span className="pill unlabeled">{payload.model.family}</span>
            )}
          </div>
        </div>
      </div>

      <h4 style={{ margin: "0 0 8px", fontSize: 14 }}>
        All classes, highest probability first
      </h4>
      <Bars items={payload.top} highlight={p.label} />

      {payload.similarities ? (
        <>
          <h4 style={{ margin: "18px 0 8px", fontSize: 14 }}>
            Cosine to each class mean
          </h4>
          <dl className="facts">
            {payload.similarities.map((t) => (
              <div key={t.label} style={{ display: "contents" }}>
                <dt>{t.label}</dt>
                <dd>{t.p.toFixed(3)}</dd>
              </div>
            ))}
          </dl>
        </>
      ) : null}

      <p style={{ color: "var(--muted)", fontSize: 13, marginTop: 16 }}>
        {payload.model.family === "adacm"
          ? "The margin is rebuilt from the final EMA teacher on the labelled split; classes with few labelled examples get a noisier bar."
          : "This model does not use an acceptance margin: it never generates pseudo-labels."}
      </p>
    </>
  );
}

"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Nav from "../../components/Nav";
import Modal from "../../components/Modal";
import Steps from "../../components/Steps";
import ModelPicker from "../../components/ModelPicker";
import Tex from "../../components/Tex";
import { jget, jpost, imgUrl } from "../../lib/api";

const BUDGETS = [100, 400, 2000, 4000];
const PAGE = 40;

export default function TrainPage() {
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("adacm-100");
  const [budget, setBudget] = useState(100);
  const [only, setOnly] = useState("");
  const [query, setQuery] = useState("");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [explain, setExplain] = useState(null);
  const [stats, setStats] = useState(null);

  useEffect(() => {
    jget("/api/models").then(setModels).catch(() => {});
  }, []);

  useEffect(() => {
    const t = setTimeout(() => setQ(query.trim()), 300);
    return () => clearTimeout(t);
  }, [query]);

  useEffect(() => {
    setPage(0);
  }, [budget, only, q]);

  // Switching the dataset moves an Ada-CM / supervised choice to the same
  // budget, so the dropdowns stay in sync without forcing it.
  const onBudget = (next) => {
    setBudget(next);
    setModel((current) => {
      const [family, old] = current.split("-");
      return family === "adacm" || family === "supervised"
        ? `${family}-${next}`
        : current;
    });
  };

  useEffect(() => {
    jget(`/api/dataset/${budget}/stats`).then(setStats).catch(() => setStats(null));
  }, [budget]);

  useEffect(() => {
    let live = true;
    setError("");
    const params = new URLSearchParams({
      offset: String(page * PAGE),
      limit: String(PAGE),
      q,
      only,
    });
    jget(`/api/train/${budget}/samples?${params}`)
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [budget, only, q, page]);

  const open = useCallback(
    async (row) => {
      setExplain({ row, payload: null, error: "" });
      try {
        const payload = await jpost(`/api/train/${budget}/explain`, {
          split: row.split,
          idx: row.idx,
          model,
        });
        setExplain({ row, payload });
      } catch (e) {
        setExplain({ row, payload: null, error: e.message });
      }
    },
    [budget, model]
  );

  const pages = data ? Math.ceil(data.total / PAGE) : 0;
  const rows = data?.rows || [];

  const summary = useMemo(() => {
    if (!stats) return "";
    return `${stats.labeled.toLocaleString()} labelled · ${stats.unlabeled.toLocaleString()} unlabelled · ${stats.test.toLocaleString()} test`;
  }, [stats]);

  return (
    <>
      <Nav />
      <main className="wrap">
        <h1>Train</h1>
        <p className="lede">
          Every image the model saw while training, for one label budget. The
          rows are sorted with the labelled ones first. Open <em>Explain</em> on
          any row to follow the exact processing of the chosen model: the weak
          views, the pseudo-label and its margin for Ada-CM, the cross-entropy
          branch for the supervised control, the frozen features for the
          starting backbone.
        </p>

        <div className="card">
          <div className="row">
            <label className="field">
              Dataset
              <select
                value={budget}
                onChange={(e) => onBudget(Number(e.target.value))}
              >
                {BUDGETS.map((b) => (
                  <option key={b} value={b}>
                    RAF-DB missing labels · {b}
                  </option>
                ))}
              </select>
            </label>

            <ModelPicker models={models} value={model} onChange={setModel} />

            <label className="field">
              Rows
              <select value={only} onChange={(e) => setOnly(e.target.value)}>
                <option value="">All</option>
                <option value="labeled">Labelled only</option>
                <option value="unlabeled">Unlabelled only</option>
              </select>
            </label>

            <label className="field" style={{ flex: 1, minWidth: 200 }}>
              Search path
              <input
                type="search"
                placeholder="train/4/train_08180"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>

            <div className="spacer" />
            <div style={{ color: "var(--muted)", fontSize: 13 }}>{summary}</div>
          </div>
        </div>

        <div className="card" style={{ marginTop: 16, padding: 0, overflow: "hidden" }}>
          <table className="grid">
            <thead>
              <tr>
                <th style={{ width: 64 }}>Image</th>
                <th>Path</th>
                <th style={{ width: 110 }}>Split</th>
                <th style={{ width: 130 }}>Label</th>
                <th style={{ width: 110 }} />
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={`${r.split}-${r.idx}`}>
                  <td>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img className="thumb" src={imgUrl(r.thumb)} alt={r.path} />
                  </td>
                  <td className="mono">{r.path}</td>
                  <td>
                    <span className={`pill ${r.labeled ? "labeled" : "unlabeled"}`}>
                      {r.labeled ? "labelled" : "unlabelled"}
                    </span>
                  </td>
                  <td>{r.labeled ? r.label : <span style={{ color: "var(--muted)" }}>—</span>}</td>
                  <td>
                    <button className="ghost" onClick={() => open(r)}>
                      Explain
                    </button>
                  </td>
                </tr>
              ))}
              {!rows.length && !error ? (
                <tr>
                  <td colSpan={5} className="center">
                    Loading…
                  </td>
                </tr>
              ) : null}
              {error ? (
                <tr>
                  <td colSpan={5} className="center err">
                    {error}
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>

        <div className="pager">
          <span>
            {data ? `${data.total.toLocaleString()} rows · page ${page + 1} of ${Math.max(pages, 1)}` : ""}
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

        <details className="card" style={{ marginTop: 16 }}>
          <summary style={{ cursor: "pointer", fontWeight: 600 }}>
            The training loop this page illustrates
          </summary>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src="/method.png"
            alt="one Ada-CM training iteration"
            style={{ maxWidth: "100%", marginTop: 14 }}
          />
        </details>
      </main>

      {explain ? (
        <Modal
          title={`How this image is processed · ${explain.row.path}`}
          onClose={() => setExplain(null)}
          wide
        >
          {!explain.payload && !explain.error ? (
            <p className="center">Running the model on the image…</p>
          ) : null}
          {explain.error ? <p className="err">{explain.error}</p> : null}
          {explain.payload ? (
            <>
              <p style={{ color: "var(--muted)", marginTop: 0 }}>
                Model <strong>{explain.payload.model.name}</strong> · prediction{" "}
                <strong>{explain.payload.prediction.label}</strong> at{" "}
                {explain.payload.prediction.confidence.toFixed(3)}
                {explain.payload.prediction.threshold != null ? (
                  <>
                    {" "}· margin{" "}
                    {explain.payload.prediction.threshold.toFixed(3)} ·{" "}
                    {explain.payload.prediction.accepted ? "accepted" : "rejected"}
                  </>
                ) : null}
              </p>
              <Steps
                steps={explain.payload.steps}
                highlight={explain.payload.prediction.label}
              />
            </>
          ) : null}
        </Modal>
      ) : null}
    </>
  );
}

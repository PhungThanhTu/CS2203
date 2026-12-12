"use client";

import Bars from "./Bars";
import Tex from "./Tex";
import { imgUrl } from "../lib/api";

function Win({ win }) {
  if (!win) return null;
  const bits = [];
  if (win.crop) bits.push(`crop ${win.crop[0]},${win.crop[1]}`);
  if (win.padding) bits.push(`pad ${win.padding}`);
  if (win.flip) bits.push("flipped");
  if (win.ops && win.ops.length) bits.push(win.ops.join(" + "));
  return <span>{bits.join(" · ")}</span>;
}

export default function Steps({ steps, highlight }) {
  return (
    <div>
      {steps.map((step) => (
        <section className="step done" key={step.id}>
          <h4>{step.title}</h4>
          {step.body ? <p>{step.body}</p> : null}

          {step.formula ? (
            <div style={{ margin: "10px 0 12px" }}>
              <Tex tex={step.formula} display />
            </div>
          ) : null}

          {step.image ? (
            <div className="imgrow">
              <div className="imgbox">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={imgUrl(step.image)} alt={step.id} />
              </div>
            </div>
          ) : null}

          {step.views ? (
            <div className="imgrow">
              {step.views.map((view, i) => (
                <div className="imgbox" key={i}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={imgUrl(view.image)} alt={`view ${i + 1}`} />
                  <div className="cap">
                    view {i + 1} · <Win win={view.window} />
                  </div>
                  <div className="cap" style={{ marginTop: 6 }}>
                    says <strong>{view.argmax}</strong>
                  </div>
                  <div style={{ marginTop: 8 }}>
                    <Bars items={view.probs} highlight={view.argmax} />
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          {step.probs ? (
            <div style={{ marginTop: 10 }}>
              <Bars items={step.probs} highlight={highlight} />
            </div>
          ) : null}

          {step.facts ? (
            <dl className="facts" style={{ marginTop: 12 }}>
              {step.facts.map((f, i) => (
                <div key={`${f.k}-${i}`} style={{ display: "contents" }}>
                  <dt>
                    <Tex tex={f.ktex} fallback={f.k} />
                  </dt>
                  <dd>
                    <Tex tex={f.vtex} fallback={f.v} />
                  </dd>
                </div>
              ))}
            </dl>
          ) : null}
        </section>
      ))}
    </div>
  );
}

"use client";

import katex from "katex";

export default function Tex({ tex, fallback = null, display = false }) {
  if (!tex) return <>{fallback}</>;
  let html;
  try {
    html = katex.renderToString(tex, {
      throwOnError: false,
      displayMode: display,
      output: "html",
    });
  } catch {
    return <>{fallback ?? tex}</>;
  }
  return (
    <span
      className={display ? "tex-block" : "tex"}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

// Empty by default: the browser calls /api on the same origin and Next
// proxies it to the Python service (see next.config.mjs). That keeps the demo
// working behind a tunnel, where 127.0.0.1 would mean the visitor's machine.
export const API = process.env.NEXT_PUBLIC_API ?? "";

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ? JSON.stringify(body.detail) : detail;
    } catch {}
    throw new Error(`${res.status} ${detail}`);
  }
  return res.json();
}

export async function jget(path) {
  return handle(await fetch(API + path));
}

export async function jpost(path, body) {
  return handle(
    await fetch(API + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    })
  );
}

export async function upload(path, form) {
  return handle(await fetch(API + path, { method: "POST", body: form }));
}

export function imgUrl(path) {
  if (!path) return "";
  if (path.startsWith("data:")) return path;
  return API + path;
}

export function pct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

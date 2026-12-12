import { fileURLToPath } from "node:url";

const API_ORIGIN = process.env.API_ORIGIN || "http://127.0.0.1:8888";

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Keep the tracing root inside web/frontend; the repository has other
  // lockfiles above it that would otherwise be picked up.
  outputFileTracingRoot: fileURLToPath(new URL(".", import.meta.url)),
  // The site and the API are served from one origin: the browser calls /api
  // and Next proxies it to the Python service. That is what lets the demo sit
  // behind a tunnel without leaking 127.0.0.1 into the visitor's browser.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_ORIGIN}/api/:path*` }];
  },
  env: {
    // Set NEXT_PUBLIC_API only to point the browser at a different origin.
    NEXT_PUBLIC_API: process.env.NEXT_PUBLIC_API || "",
  },
};

export default nextConfig;

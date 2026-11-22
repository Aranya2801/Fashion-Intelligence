import type { NextConfig } from "next";

const API = process.env.ARANYA_API_URL ?? "http://localhost:8000";

const config: NextConfig = {
  output: "standalone",
  async rewrites() {
    // Same-origin proxy: the browser talks to /api/*, Next forwards to FastAPI.
    return [{ source: "/api/v1/:path*", destination: `${API}/api/v1/:path*` }];
  },
};
export default config;

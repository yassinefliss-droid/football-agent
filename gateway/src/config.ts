export interface Config {
  port: number;
  upstreamUrl: string;
  upstreamTimeoutMs: number;
  apiKeys: string[];
  rateLimitPerMin: number;
  corsOrigins: string[];
}

const list = (value: string | undefined): string[] =>
  (value ?? "").split(",").map((s) => s.trim()).filter(Boolean);

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  return {
    port: Number(env.PORT ?? 3000),
    upstreamUrl: (env.UPSTREAM_URL ?? "http://localhost:8000").replace(/\/+$/, ""),
    upstreamTimeoutMs: Number(env.UPSTREAM_TIMEOUT_MS ?? 120_000),
    apiKeys: list(env.GATEWAY_API_KEYS),
    rateLimitPerMin: Number(env.RATE_LIMIT_PER_MIN ?? 20),
    corsOrigins: list(env.CORS_ORIGINS ?? "*"),
  };
}

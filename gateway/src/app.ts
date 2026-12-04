import { createHash, timingSafeEqual } from "node:crypto";
import cors from "@fastify/cors";
import rateLimit from "@fastify/rate-limit";
import Fastify, { type FastifyInstance, type FastifyRequest } from "fastify";
import { z } from "zod";
import type { Config } from "./config.js";

const AskBody = z.object({ question: z.string().trim().min(3).max(500) });

export interface Answer {
  answer: string;
  tool_calls: { tool: string; args: Record<string, unknown>; output: string }[];
  latency_s: number;
}

const digest = (value: string) => createHash("sha256").update(value).digest();

/** Constant-time comparison: hashing first gives equal-length buffers. */
function isValidKey(candidate: string | undefined, keys: string[]): boolean {
  if (!candidate) return false;
  const hash = digest(candidate);
  return keys.map((k) => timingSafeEqual(hash, digest(k))).some(Boolean);
}

/**
 * Builds the gateway. `fetchImpl` is injectable so tests never need the Python service.
 * The gateway owns the cross-cutting concerns (auth, rate limit, validation, timeout,
 * error mapping, request ids); the Python service only runs the agent.
 */
export async function buildApp(config: Config, fetchImpl: typeof fetch = fetch): Promise<FastifyInstance> {
  const app = Fastify({ logger: process.env.NODE_ENV !== "test", genReqId: () => crypto.randomUUID() });
  const authEnabled = config.apiKeys.length > 0;
  if (!authEnabled) app.log.warn("GATEWAY_API_KEYS is empty: authentication is disabled");

  await app.register(cors, { origin: config.corsOrigins.includes("*") ? true : config.corsOrigins });

  const clientKey = (req: FastifyRequest) => (req.headers["x-api-key"] as string | undefined) ?? req.ip;
  await app.register(rateLimit, {
    max: config.rateLimitPerMin,
    timeWindow: "1 minute",
    keyGenerator: clientKey,
    allowList: (req) => req.url === "/health",
  });

  app.addHook("onSend", async (req, reply) => {
    reply.header("x-request-id", req.id);
  });

  app.get("/health", async (_req, reply) => {
    try {
      const res = await fetchImpl(`${config.upstreamUrl}/health`, { signal: AbortSignal.timeout(3000) });
      const upstream = (await res.json()) as Record<string, unknown>;
      return { status: "ok", upstream };
    } catch {
      return reply.code(503).send({ status: "degraded", upstream: "unreachable" });
    }
  });

  app.post("/v1/ask", async (req, reply) => {
    if (authEnabled && !isValidKey(req.headers["x-api-key"] as string | undefined, config.apiKeys)) {
      return reply.code(401).send({ error: "unauthorized", message: "Missing or invalid x-api-key header" });
    }

    const parsed = AskBody.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: "invalid_request", details: parsed.error.flatten().fieldErrors });
    }

    const started = performance.now();
    let upstream: Response;
    try {
      upstream = await fetchImpl(`${config.upstreamUrl}/ask`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-request-id": req.id },
        body: JSON.stringify(parsed.data),
        signal: AbortSignal.timeout(config.upstreamTimeoutMs),
      });
    } catch (err) {
      const timedOut = err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
      req.log.error({ err }, "upstream call failed");
      return timedOut
        ? reply.code(504).send({ error: "upstream_timeout", message: "The agent took too long to answer" })
        : reply.code(502).send({ error: "upstream_unreachable", message: "The agent service is unreachable" });
    }

    if (!upstream.ok) {
      req.log.error({ status: upstream.status }, "upstream returned an error");
      // Pass rate limits through (the LLM provider may be throttling); hide everything else behind 502.
      const status = upstream.status === 429 ? 429 : 502;
      return reply.code(status).send({ error: "upstream_error", upstream_status: upstream.status });
    }

    const answer = (await upstream.json()) as Answer;
    return { ...answer, gateway_latency_s: Number(((performance.now() - started) / 1000).toFixed(2)) };
  });

  return app;
}

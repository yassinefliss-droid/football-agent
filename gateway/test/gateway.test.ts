import { describe, expect, it, vi } from "vitest";
import { buildApp } from "../src/app.js";
import type { Config } from "../src/config.js";

process.env.NODE_ENV = "test";

const base: Config = {
  port: 0, upstreamUrl: "http://agent:8000", upstreamTimeoutMs: 1000,
  apiKeys: ["secret"], rateLimitPerMin: 100, corsOrigins: ["*"],
};
const agentAnswer = { answer: "Brazil", tool_calls: [], latency_s: 1.2 };
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const ask = (app: Awaited<ReturnType<typeof buildApp>>, body: unknown, key: string | null = "secret") =>
  app.inject({ method: "POST", url: "/v1/ask", payload: body as object, headers: key ? { "x-api-key": key } : {} });

describe("gateway", () => {
  it("rejects a missing or wrong API key", async () => {
    const app = await buildApp(base, vi.fn());
    expect((await ask(app, { question: "Who won?" }, null)).statusCode).toBe(401);
    expect((await ask(app, { question: "Who won?" }, "nope")).statusCode).toBe(401);
  });

  it("validates the question", async () => {
    const fetchMock = vi.fn();
    const app = await buildApp(base, fetchMock);
    expect((await ask(app, { question: "hi" })).statusCode).toBe(400);
    expect((await ask(app, { question: "x".repeat(501) })).statusCode).toBe(400);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("forwards a valid question and adds gateway latency and a request id", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => json(agentAnswer));
    const app = await buildApp(base, fetchMock);
    const res = await ask(app, { question: "  Who won the 1970 World Cup?  " });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({ answer: "Brazil", gateway_latency_s: expect.any(Number) });
    expect(res.headers["x-request-id"]).toBeTruthy();
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("http://agent:8000/ask");
    expect(JSON.parse(init.body)).toEqual({ question: "Who won the 1970 World Cup?" });
  });

  it("maps upstream failures to clean errors", async () => {
    const down = await buildApp(base, vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    expect((await ask(down, { question: "Who won?" })).statusCode).toBe(502);

    const slow = await buildApp(base, vi.fn().mockRejectedValue(new DOMException("t", "TimeoutError")));
    expect((await ask(slow, { question: "Who won?" })).statusCode).toBe(504);

    const throttled = await buildApp(base, vi.fn().mockResolvedValue(json({}, 429)));
    expect((await ask(throttled, { question: "Who won?" })).statusCode).toBe(429);

    const broken = await buildApp(base, vi.fn().mockResolvedValue(json({}, 500)));
    expect((await ask(broken, { question: "Who won?" })).statusCode).toBe(502);
  });

  it("rate-limits per API key", async () => {
    const app = await buildApp({ ...base, rateLimitPerMin: 2 }, vi.fn().mockImplementation(async () => json(agentAnswer)));
    const codes = [];
    for (let i = 0; i < 3; i++) codes.push((await ask(app, { question: "Who won?" })).statusCode);
    expect(codes).toEqual([200, 200, 429]);
  });

  it("allows anonymous access when no key is configured", async () => {
    const app = await buildApp({ ...base, apiKeys: [] }, vi.fn().mockImplementation(async () => json(agentAnswer)));
    expect((await ask(app, { question: "Who won?" }, null)).statusCode).toBe(200);
  });

  it("reports health, degraded when the agent is down", async () => {
    const ok = await buildApp(base, vi.fn().mockResolvedValue(json({ status: "ok" })));
    expect((await ok.inject({ method: "GET", url: "/health" })).statusCode).toBe(200);
    const down = await buildApp(base, vi.fn().mockRejectedValue(new Error("down")));
    expect((await down.inject({ method: "GET", url: "/health" })).statusCode).toBe(503);
  });
});

import { describe, expect, it } from "vitest";
import {
  formatBytes,
  formatInflightDecodeSpeed,
  formatTokenCount,
  liveElapsedMs,
  requestHeader,
  sessionID,
} from "./inflight";

describe("inflight helpers", () => {
  it("looks up headers case-insensitively", () => {
    expect(requestHeader({ "User-Agent": "agent" }, "user-agent")).toBe("agent");
  });

  it("uses configured session header precedence", () => {
    const headers = { "X-Litellm-Session-Id": "second", "X-Session-Id": "first" };
    expect(sessionID(headers, ["x-session-id", "x-litellm-session-id"])).toBe("first");
  });

  it("formats byte counts", () => {
    expect(formatBytes(42)).toBe("42 B");
    expect(formatBytes(2048)).toBe("2.00 KB");
  });

  it("advances server elapsed time from a client-local receipt time", () => {
    expect(liveElapsedMs(250, 1_000, 2_500)).toBe(1_750);
  });

  it("formats estimated and exact token counts", () => {
    expect(formatTokenCount(0, true)).toBe("-");
    expect(formatTokenCount(1234, true)).toBe("~1,234");
    expect(formatTokenCount(1234, false)).toBe("1,234");
  });

  it("formats live decode speed after first token", () => {
    expect(formatInflightDecodeSpeed({ output_tokens: 0, first_token_ms: 100, elapsed_ms: 1000 })).toBe("-");
    expect(formatInflightDecodeSpeed({ output_tokens: 50, first_token_ms: 500, elapsed_ms: 550 })).toBe("-");
    expect(
      formatInflightDecodeSpeed({
        output_tokens: 100,
        output_tokens_est: true,
        first_token_ms: 500,
        elapsed_ms: 2500,
      })
    ).toBe("~50.0 t/s");
    expect(
      formatInflightDecodeSpeed({
        output_tokens: 100,
        output_tokens_est: false,
        first_token_ms: 500,
        elapsed_ms: 2500,
      })
    ).toBe("50.0 t/s");
  });
});

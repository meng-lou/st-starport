import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  acquireIllustSlot,
  gateAvailability,
  imageTimeoutSeconds,
  ImageRequestTimeout,
  IllustHttpError,
  parseRetryHintMs,
  resetIllustGatesForTest,
  runWithIllustRateLimit,
} from './illustRateLimit';

describe('illustRateLimit (staggered concurrency + HTTP 429 self-healing)', () => {
  beforeEach(() => {
    resetIllustGatesForTest();
  });

  it('times only in-flight requests, frees a stalled gate once and ignores late completion', async () => {
    vi.useFakeTimers();
    try {
      expect([undefined, NaN, 15, 300, 9999].map(imageTimeoutSeconds)).toEqual([180,180,30,300,1800]);
      const gate = 'nai';
      const opts = { minIntervalMs: 0, timeoutMs: 10000 };
      let late!: (value: string) => void;
      const hung = vi.fn((_signal: AbortSignal) => new Promise<string>(r => { late = r; }));
      const first = runWithIllustRateLimit(gate, hung, opts).catch(e => e);
      await vi.advanceTimersByTimeAsync(0);
      const onWait = vi.fn();
      const next = vi.fn(() => new Promise<string>(resolve => setTimeout(() => resolve('done'), 9000)));
      const second = runWithIllustRateLimit(gate, next, {...opts, onWait});
      await vi.advanceTimersByTimeAsync(5000);
      expect(onWait).toHaveBeenLastCalledWith(1, 5);
      expect(next).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(5000);
      expect(await first).toBeInstanceOf(ImageRequestTimeout);
      expect(hung.mock.calls[0][0].aborted).toBe(true);
      late('lost');
      expect(gateAvailability(gate, 1).busy).toBe(true);
      await vi.advanceTimersByTimeAsync(9000);
      expect(await second).toBe('done');
      expect(hung).toHaveBeenCalledOnce();
      expect(next).toHaveBeenCalledOnce();
      expect(gateAvailability(gate, 1).busy).toBe(false);
      expect(vi.getTimerCount()).toBe(0);
    } finally { vi.useRealTimers(); }
  });

  it('expires overdue mobile jobs on resume even if browser timers were suspended', async () => {
    vi.useFakeTimers();
    const page = new EventTarget();
    vi.stubGlobal('document', page);
    try {
      const job = runWithIllustRateLimit('nai', () => new Promise<never>(() => {})).catch(e => e);
      await vi.advanceTimersByTimeAsync(0);
      vi.setSystemTime(Date.now() + 181000);
      page.dispatchEvent(new Event('visibilitychange'));
      expect(await job).toBeInstanceOf(ImageRequestTimeout);
      expect(gateAvailability('nai', 1).busy).toBe(false);
      expect(vi.getTimerCount()).toBe(0);
    } finally { vi.unstubAllGlobals(); vi.useRealTimers(); }
  });

  it('removes a cancelled waiter and releases a running task even when it ignores abort', async () => {
    const a = new AbortController(), b = new AbortController();
    const first = runWithIllustRateLimit('a', () => new Promise<never>(()=>{}), {signal:a.signal,minIntervalMs:0});
    const waiting = vi.fn(async () => 'must not run');
    const second = runWithIllustRateLimit('a', waiting, {signal:b.signal,onWait:vi.fn()});
    await Promise.resolve();
    b.abort();
    await expect(second).rejects.toMatchObject({name:'AbortError'});
    a.abort();
    await expect(first).rejects.toMatchObject({name:'AbortError'});
    expect(waiting).not.toHaveBeenCalled();
    expect(gateAvailability('a',1).busy).toBe(false);
  });

  it('parses Retry-After header and Chinese/English gateway rate-limit body messages', () => {
    expect(parseRetryHintMs('2', '')).toBe(2300);
    expect(
      parseRetryHintMs(
        null,
        '{"detail":"GPT 生图请求过于频繁：同一账号或同一 IP 每 1 秒只能请求一次，请 1 秒后重试"}',
      ),
    ).toBe(1350);
    expect(parseRetryHintMs(null, 'Rate limited, please retry after 3 seconds')).toBe(3350);
    expect(parseRetryHintMs(null, 'invalid api key')).toBeNull();
  });

  it('staggers simultaneous multi-concurrency launches by minIntervalMs while still running in parallel', async () => {
    let clock = 1000;
    const launches: number[] = [];
    const sleeps: number[] = [];

    const now = () => clock;
    const sleep = async (ms: number) => {
      sleeps.push(ms);
      const target = clock + ms;
      await Promise.resolve();
      if (target > clock) clock = target;
    };

    // 3 concurrent tasks start at the exact same timestamp (clock = 1000) with concurrency = 3 and minInterval = 1500ms
    const [r1, r2, r3] = await Promise.all([
      acquireIllustSlot('openai::test', { concurrency: 3, minIntervalMs: 1500, now, sleep }).then((rel) => {
        launches.push(clock);
        return rel;
      }),
      acquireIllustSlot('openai::test', { concurrency: 3, minIntervalMs: 1500, now, sleep }).then((rel) => {
        launches.push(clock);
        return rel;
      }),
      acquireIllustSlot('openai::test', { concurrency: 3, minIntervalMs: 1500, now, sleep }).then((rel) => {
        launches.push(clock);
        return rel;
      }),
    ]);

    expect(launches[0]).toBe(1000);
    expect(sleeps).toEqual([1500, 3000]);
    r1();
    r2();
    r3();
  });

  it('automatically retries HTTP 429 and recovers without throwing, while immediately failing on 401', async () => {
    let attempts = 0;
    const retryNotices: number[] = [];

    const okResult = await runWithIllustRateLimit(
      'openai::windfarbey',
      async () => {
        attempts++;
        if (attempts === 1) {
          throw new IllustHttpError('HTTP 429: 请 1 秒后重试', 429, 1350);
        }
        return 'image_ok';
      },
      {
        concurrency: 2,
        minIntervalMs: 0,
        sleep: async () => {},
        random: () => 0,
        onRetry: (info) => retryNotices.push(info.attempt),
      },
    );

    expect(okResult).toBe('image_ok');
    expect(attempts).toBe(2);
    expect(retryNotices).toEqual([1]);

    // 401 should NOT retry
    let authAttempts = 0;
    await expect(
      runWithIllustRateLimit(
        'openai::windfarbey',
        async () => {
          authAttempts++;
          throw new IllustHttpError('HTTP 401 Unauthorized', 401, null);
        },
        { minIntervalMs: 0, sleep: async () => {} },
      ),
    ).rejects.toThrow('401');
    expect(authAttempts).toBe(1);
  });
});

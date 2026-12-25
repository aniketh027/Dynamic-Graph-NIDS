export const shortDateFmt = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
});

export const weekdayDateFmt = new Intl.DateTimeFormat("en-US", {
  weekday: "short",
  month: "short",
  day: "numeric",
});

export const hmsTimeFmt = new Intl.DateTimeFormat("en-US", {
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});

// `Intl.NumberFormat.prototype.format` is a bound getter — safe to extract.
export const intFmt = new Intl.NumberFormat("en-US").format;

const MAX_TIME_AXIS_TICKS = 64;

export function timeAxisTicks(startMs: number, endMs: number, count: number) {
  if (!Number.isInteger(count) || count < 1) return [];
  if (!Number.isFinite(new Date(startMs).getTime()) || !Number.isFinite(new Date(endMs).getTime())) return [];
  if (startMs === endMs) return [startMs];
  if (count === 1) return [startMs + (endMs - startMs) / 2];
  const tickCount = Math.min(count, MAX_TIME_AXIS_TICKS);
  const step = (endMs - startMs) / (tickCount - 1);
  return Array.from({ length: tickCount }, (_, index) => startMs + index * step);
}

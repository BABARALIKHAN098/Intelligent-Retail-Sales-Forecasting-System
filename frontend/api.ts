export async function api(path: string, body?: unknown) {
  let response: Response;
  try {
    response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: { "Content-Type": "application/json", "X-Retail": "1" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw Error("Connection unavailable. Check your network and retry.");
  }
  const value = await response.json().catch(() => null);
  if (!response.ok) {
    if (
      [401, 403].includes(response.status) &&
      path != "/api/login" &&
      path != "/api/me"
    )
      window.dispatchEvent(new Event("recheck"));
    const d = value?.detail;
    throw Object.assign(
      Error(
        Array.isArray(d)
          ? d
              .map(
                (e: any) =>
                  e.loc
                    .slice(1)
                    .map((x: any) => (typeof x === "number" ? x + 1 : x))
                    .join(" ") +
                  " · " +
                  e.msg,
              )
              .join("\n")
          : d || "Service unavailable. Please retry.",
      ),
      { status: response.status },
    );
  }
  return value;
}
export type Day = { date: string; predicted_sales: number };
export type Catalog = {
  model: string;
  scope: string;
  decision: string;
  trainer_run_id: string;
  feature_version: string;
  start: string;
  end: string;
  series: string[][];
};
export const date = (s: string, full = false) =>
  new Date(s + "T00:00:00Z").toLocaleDateString("en-US", {
    timeZone: "UTC",
    month: "short",
    day: "numeric",
    year: full ? "numeric" : undefined,
  });
export const units = (n: number) => n.toFixed(2);
export function summary(days: Day[]) {
  const total = days.reduce((s, d) => s + d.predicted_sales, 0);
  const peak = Math.max(...days.map((d) => d.predicted_sales));
  const peaks = days.filter((d) => d.predicted_sales === peak);
  return {
    total,
    average: total / days.length,
    peak: peaks[0],
    tie: peaks.length > 1,
  };
}
export function matches(c: Catalog, v: Catalog) {
  return (
    c.trainer_run_id === v.trainer_run_id &&
    c.model === v.model &&
    c.feature_version === v.feature_version &&
    c.scope === v.scope &&
    c.decision === v.decision
  );
}
export function validate(c: Catalog, v: any, store: string, item: string) {
  const days: Day[] = v.predictions;
  return (
    matches(c, v) &&
    v.store_id === store &&
    v.item_id === item &&
    days.length === 28 &&
    days[27].date === c.end &&
    days.every(
      (d, i) =>
        Date.parse(d.date) === Date.parse(c.start) + 86400000 * i &&
        Number.isFinite(d.predicted_sales) &&
        d.predicted_sales >= 0,
    )
  );
}

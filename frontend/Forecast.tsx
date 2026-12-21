import { useEffect, useState, useRef } from "react";
import {
  ArrowRight,
  ArrowLeft,
  CalendarDays,
  ChartSpline,
  Table2,
  TriangleAlert,
  ChartNoAxesCombined,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";
import {
  api,
  date,
  summary,
  units,
  validate,
  matches,
  type Day,
  type Catalog,
} from "./api";

function Scope({ c }: { c: Catalog }) {
  return (
    <>
      <div className="scope">
        <span>
          <CalendarDays />
          {date(c.start, true)} – {date(c.end, true)}
        </span>
        <strong>
          Historical replay ·{" "}
          {c.scope === "sample"
            ? "Sample · Diagnostic only"
            : "Full · Accepted"}
        </strong>
      </div>
      <div className="warning">
        <TriangleAlert />
        These estimates replay past dates. Do not use them to place orders.
      </div>
    </>
  );
}
const modelName = (m: string) =>
  m === "lightgbm" ? "LightGBM" : m.replaceAll("_", " ");
function Results({
  days,
  table,
  setTable,
}: {
  days: Day[];
  table: boolean;
  setTable: (x: boolean) => void;
}) {
  const { total, average, peak, tie } = summary(days);
  return (
    <section className="panel result">
      <div className="stats">
        <div>
          Predicted units over 28 days
          <b>
            {units(total)} <small>units</small>
          </b>
        </div>
        <div>
          Daily average
          <b>
            {units(average)} <small>units</small>
          </b>
        </div>
        <div>
          Peak day {tie && "· earliest tie"}
          <b>
            {date(peak.date)}{" "}
            <small>· {units(peak.predicted_sales)} units</small>
          </b>
        </div>
      </div>
      <div className="between">
        <h2>Daily demand</h2>
        <div className="tabs">
          <button aria-pressed={!table} onClick={() => setTable(false)}>
            <ChartSpline />
            Chart
          </button>
          <button aria-pressed={table} onClick={() => setTable(true)}>
            <Table2 />
            Table
          </button>
        </div>
      </div>
      {!table ? (
        <div aria-label="Daily expected units. Use Table to read all values.">
          <small>Predicted units</small>
          <ResponsiveContainer width="100%" height={320}>
            <AreaChart
              data={days}
              margin={{ top: 16, right: 24, left: -14, bottom: 8 }}
            >
              <defs>
                <linearGradient id="wash" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="#007c73" stopOpacity=".16" />
                  <stop offset="100%" stopColor="#007c73" stopOpacity=".01" />
                </linearGradient>
              </defs>
              <CartesianGrid
                vertical={false}
                stroke="#dce5e5"
                strokeDasharray="4 4"
              />
              <XAxis
                dataKey="date"
                tickFormatter={(s) => date(s)}
                minTickGap={25}
                tickMargin={12}
                axisLine={false}
                tickLine={false}
              />
              <YAxis domain={[0, "auto"]} axisLine={false} tickLine={false} />
              <Tooltip
                labelFormatter={(s) => date(String(s), true)}
                formatter={(v) => [units(Number(v)), "Predicted units"]}
              />
              <Area
                dataKey="predicted_sales"
                isAnimationActive={false}
                stroke="#00685e"
                strokeWidth={2.5}
                fill="url(#wash)"
                dot={{ r: 3, fill: "white", strokeWidth: 2 }}
              />
            </AreaChart>
          </ResponsiveContainer>
          <small>Replay date</small>
        </div>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Date</th>
              <th>Weekday</th>
              <th>Predicted units</th>
            </tr>
          </thead>
          <tbody>
            {days.map((d) => (
              <tr key={d.date}>
                <td>{date(d.date, true)}</td>
                <td>
                  {new Date(d.date).toLocaleDateString("en-US", {
                    weekday: "long",
                    timeZone: "UTC",
                  })}
                </td>
                <td>{units(d.predicted_sales)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p>Fractional units represent expected demand.</p>
    </section>
  );
}
function Performance({ c, analyst }: { c: Catalog; analyst: boolean }) {
  const [days, setDays] = useState<any[]>();
  useEffect(() => {
    if (analyst)
      api("/api/diagnostics")
        .then((v) => setDays(matches(c, v) ? v.days : []))
        .catch(() => setDays([]));
  }, [c, analyst]);
  const [report, set] = useState<any>();
  useEffect(() => {
    api("/api/evaluation")
      .then((v) =>
        set(matches(c, v) && c.start === v.start && c.end === v.end ? v : null),
      )
      .catch(() => set(null));
  }, [c]);
  if (!report)
    return (
      <p role="status">
        {report === null
          ? "Performance data unavailable for this model."
          : "Loading evaluation…"}
      </p>
    );
  const fmt = (m: any, key: string) => {
    const v = m[key];
    if (v == null)
      return (
        "Unavailable" +
        (key === "wrmsse" && m.wrmsse_reason === "incomplete_hierarchy"
          ? " — incomplete hierarchy"
          : key === "wape"
            ? " — zero demand"
            : " — no value reported")
      );
    return key === "coverage"
      ? Number((100 * v).toFixed(2)) + "%"
      : key === "wape"
        ? units(v) + "%"
        : (key === "bias" && v > 0 ? "+" : "") + v.toFixed(3);
  };
  return (
    <section className="panel">
      <h2>
        {report.population} series · {report.metrics.model.count} holdout
        observations
      </h2>
      <p>
        Across all evaluated products in the replay interval. The seasonal
        baseline repeats sales from 28 days earlier.
      </p>
      <table className="metrics">
        <thead>
          <tr>
            <th>Measure</th>
            <th>{modelName(c.model)}</th>
            <th>Seasonal baseline</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries({
            mae: "MAE · mean absolute error",
            rmse: "RMSE · root mean squared error",
            wape: "WAPE · weighted absolute percentage error",
            bias: "Signed bias · average error",
            coverage: "Coverage · share scored",
            wrmsse: "WRMSSE · weighted scaled error",
          }).map(([k, label]) => (
            <tr key={k}>
              <th>{label}</th>
              {["model", "baseline"].map((key) => (
                <td
                  key={key}
                  data-label={
                    key === "model" ? modelName(c.model) : "Seasonal baseline"
                  }
                >
                  {fmt(report.metrics[key], k)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Errors and bias are in units. Lower MAE is better. Positive bias means
        overforecasting.
      </p>
      {Number.isFinite(report.improvement) && (
        <strong>
          {c.decision === "diagnostic_only" ? "Diagnostic only · " : ""}
          {units(Math.abs(report.improvement))}%{" "}
          {report.improvement >= 0 ? "lower" : "higher"} MAE on this holdout.
          This does not measure future accuracy.
        </strong>
      )}
      {analyst && (
        <details>
          <summary>Forecast-day diagnostics</summary>
          {days?.length ? (
            <table>
              <thead>
                <tr>
                  <th>Day</th>
                  <th>Model MAE</th>
                  <th>Baseline MAE</th>
                </tr>
              </thead>
              <tbody>
                {days.map((d) => (
                  <tr key={d.day}>
                    <td>{d.day}</td>
                    <td>{d.model.toFixed(3)}</td>
                    <td>{d.baseline.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p>Day-level diagnostics unavailable.</p>
          )}
        </details>
      )}
    </section>
  );
}
export function Forecast({
  performance,
  go,
  support,
  analyst,
}: {
  analyst: boolean;
  performance: boolean;
  go: (x: string) => void;
  support: string;
}) {
  const [c, set] = useState<Catalog>(),
    [store, S] = useState(""),
    [item, I] = useState(""),
    [days, D] = useState<Day[]>([]),
    [table, T] = useState(false),
    [error, E] = useState(""),
    [busy, B] = useState(false);
  const seq = useRef(0);
  function clear() {
    seq.current++;
    D([]);
    E("");
    B(false);
  }
  function load() {
    clear();
    set(undefined);
    api("/api/catalog")
      .then((v) => {
        set(v);
        S(v.series[0]?.[0] || "");
        I(v.series[0]?.[1] || "");
      })
      .catch((e) => E(e.message));
  }
  useEffect(load, []);
  async function view() {
    if (!c) return;
    clear();
    B(true);
    const id = seq.current;
    try {
      const v = await api("/predict", { store_id: store, item_id: item });
      if (id !== seq.current) return;
      if (!validate(c, v, store, item))
        throw Error("The forecast changed. Refresh your options.");
      D(v.predictions);
    } catch (e: any) {
      if (id === seq.current) {
        if (e.status === 404) load();
        E(e.message);
      }
    } finally {
      if (id === seq.current) B(false);
    }
  }
  return (
    <>
      <h1>{performance ? "Model performance" : "Demand forecast"}</h1>
      {error && (
        <div role="alert">
          {error} <button onClick={load}>Refresh options</button>
        </div>
      )}
      {!c ? (
        !error && <p role="status">Loading workspace…</p>
      ) : !c.series.length ? (
        <p>No stores assigned. Request access from {support}.</p>
      ) : (
        <>
          <Scope c={c} />
          {performance ? (
            <>
              <button className="link" onClick={() => go("Forecasts")}>
                <ArrowLeft />
                Back to forecast
              </button>
              <Performance c={c} analyst={analyst} />
            </>
          ) : (
            <>
              <div className="filters">
                <label>
                  Store
                  <select
                    value={store}
                    onChange={(e) => {
                      clear();
                      S(e.target.value);
                      I("");
                    }}
                  >
                    {[...new Set(c.series.map((x) => x[0]))].map((s) => (
                      <option key={s}>{s}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Item
                  <select
                    value={item}
                    onChange={(e) => {
                      clear();
                      I(e.target.value);
                    }}
                  >
                    <option value="">Choose an item</option>
                    {c.series
                      .filter((x) => x[0] === store)
                      .map((x) => (
                        <option key={x[1]}>{x[1]}</option>
                      ))}
                  </select>
                </label>
                <button
                  className="primary"
                  onClick={view}
                  disabled={!item || busy}
                >
                  View forecast <ArrowRight />
                </button>
              </div>
              {days.length ? (
                <Results days={days} table={table} setTable={T} />
              ) : (
                <section className="panel empty" role="status">
                  <ChartNoAxesCombined size={38} />
                  <h2>{busy ? "Loading forecast…" : "Explore daily demand"}</h2>
                  <p>
                    {busy
                      ? "Checking all 28 days."
                      : "Choose a store and item, then select View forecast."}
                  </p>
                </section>
              )}
            </>
          )}
          <div className="between">
            <small>
              {modelName(c.model)} · {c.feature_version} · Run{" "}
              {c.trainer_run_id.slice(0, 8)}
            </small>
            {!performance && (
              <button className="link" onClick={() => go("Performance")}>
                Compare with baseline <ArrowRight />
              </button>
            )}
          </div>
        </>
      )}
    </>
  );
}

export function Advanced() {
  const request = useRef(0);
  const [schema, set] = useState<any>({}),
    [input, edit] = useState(""),
    [result, show] = useState<any>(),
    [error, E] = useState("");
  useEffect(() => {
    api("/api/contract")
      .then(set)
      .catch((e) => E(e.message));
  }, []);
  return (
    <>
      <h1>Advanced predictions</h1>
      <section className="panel stack">
        <h2>Provided features</h2>
        <p>
          Enter 1–28 rows as a JSON array in prediction order. Use only history
          through the target day minus 28 days. Include every field. Omit target
          and audit columns.
        </p>
        <details>
          <summary>Feature contract</summary>
          {Object.entries(schema).map(([k, v]: [string, any]) => (
            <p key={k}>
              {k} · {v.type || v.anyOf.map((a: any) => a.type).join(" or ")}
            </p>
          ))}
        </details>
        <label>
          Feature rows
          <textarea
            rows={10}
            value={input}
            onChange={(e) => {
              request.current++;
              edit(e.target.value);
              show(null);
            }}
          />
        </label>
        <button
          className="primary"
          onClick={async () => {
            E("");
            show(null);
            const id = ++request.current;
            try {
              const v = await api("/predict/features", {
                rows: JSON.parse(input),
              });
              if (request.current === id) show(v);
            } catch (e: any) {
              if (id === request.current)
                E(
                  e instanceof SyntaxError
                    ? "Enter a valid JSON array."
                    : e.message,
                );
            }
          }}
        >
          Score rows
        </button>
        {error && <div role="alert">{error}</div>}
        {result && (
          <div>
            <strong>
              Provided features · {result.scope} ·{" "}
              {result.decision.replaceAll("_", " ")}
            </strong>
            {result.predictions.map((n: number, i: number) => (
              <p key={i}>
                Row {i + 1} · {units(n)} units
              </p>
            ))}
          </div>
        )}
      </section>
    </>
  );
}

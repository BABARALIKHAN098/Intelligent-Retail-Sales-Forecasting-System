import { expect, test } from "vitest";
import { summary, validate, type Catalog } from "./api";
const catalog: Catalog = {
  model: "test",
  scope: "sample",
  decision: "diagnostic_only",
  trainer_run_id: "run",
  feature_version: "1",
  series: [["A", "B"]],
  start: "2020-01-01",
  end: "2020-01-28",
};
const predictions = Array.from({ length: 28 }, (_, i) => ({
  date: "2020-01-" + String(i + 1).padStart(2, "0"),
  predicted_sales: 1.004,
}));
const replay = { ...catalog, store_id: "A", item_id: "B", predictions };
test("uses original precision and earliest tied peak", () => {
  const s = summary(predictions);
  expect(s.peak.date).toBe(catalog.start);
  expect(s.tie).toBe(true);
  expect(s.total.toFixed(2)).toBe("28.11");
});
test("checks dates, model identity and selected keys", () => {
  expect(validate(catalog, replay, "A", "B")).toBe(true);
  for (const changes of [
    { item_id: "X" },
    { trainer_run_id: "other" },
    { predictions: predictions.slice(1) },
    { predictions: [predictions[1], ...predictions.slice(1)] },
  ]) {
    expect(validate(catalog, { ...replay, ...changes }, "A", "B")).toBe(false);
  }
});

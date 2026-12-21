import { test, expect, chromium } from "@playwright/test";
test("historical replay and privacy", async () => {
  const browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "msedge",
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    p.on("pageerror", (e) => console.error(e.message));
    const button = (name) => p.getByRole("button", { name, exact: true });
    const widths = async (name) => {
      for (const width of [360, 768, 1440]) {
        await p.setViewportSize({ width, height: 900 });
        await p.waitForTimeout(250);
        expect(
          await p.evaluate(() => document.documentElement.scrollWidth),
        ).toBeLessThanOrEqual(width);
        await p.screenshot({
          path: "test-results/" + name + width + ".png",
          fullPage: true,
        });
      }
    };
    await p.goto("http://127.0.0.1:8765");
    await p.getByLabel("Work email").fill("planner@example.org");
    await widths("login");
    await p
      .getByLabel("Password", { exact: true })
      .fill(process.env.BROWSER_PASSWORD);
    await button("Sign in").click();
    if (
      (await p.getByText("Required agreements").isVisible({ timeout: 1000 })) ||
      (await button("Save and continue")
        .waitFor({ timeout: 2000 })
        .then(() => true)
        .catch(() => false))
    ) {
      await widths("policies");
      await p
        .getByText(/I agree/)
        .first()
        .click();
      await p
        .getByText(/I agree/)
        .last()
        .click();
      await button("Reject optional").click();
      await button("Save and continue").click();
    }
    await button("View forecast").click();
    await expect(p.locator(".stats")).toContainText("30.40", {
      timeout: 30000,
    });
    await expect(p.locator(".stats")).toContainText("Apr 11");
    await expect(p.locator(".stats")).toContainText("2.38");
    await widths("chart");
    await button("Table").click();
    await expect(p.locator("tbody tr")).toHaveCount(28);
    await widths("table");
    await button("Compare with baseline").click();
    await expect(p.getByText(/15.20% lower/)).toBeVisible();
    await widths("performance");
    await button("Back to forecast").click();
    await expect(p.locator("tbody tr")).toHaveCount(28);
    await button("Account").click();
    await p.locator(".account").getByText("Account and privacy").click();
    await button("Allow optional").click();
    await button("Save preferences").click();
    await expect(p.getByText("Preferences saved.")).toBeVisible();
    await p.setViewportSize({width:360,height:900});
    await button("Reject optional").click();
    await button("Save preferences").click();
    await p.getByText("View decision history").click();
    await expect(p.getByText(/withdrawal/).first()).toBeVisible();
    await button("Start a privacy request").click();
    await expect(p.getByText(/Access .* Submitted/)).toBeVisible();
    await widths("privacy");
    await p.locator("main").getByRole("button",{name:"Sign out"}).click();
    await expect(button("Sign in")).toBeVisible();
  } finally {
    await browser.close();
  }
});

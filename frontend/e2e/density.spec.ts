/**
 * Density pass (phase 5): the two behaviours a screenshot cannot show.
 *
 * - The Results dock starts as its tab row alone, opens by itself when the
 *   first run writes to the log, and a height the user drags is still there
 *   after a reload.
 * - The main-tag chips on the blank tab are one row that scrolls sideways:
 *   a vertical mouse wheel over it scrolls it, and the chip chosen from the
 *   keyboard is scrolled into view.
 */
import { canvasNodes, expect, fixture, importFile, openApp, runGraph, test } from './app';

const dock = (page: import('@playwright/test').Page) => page.locator('[data-tour="results"]');

test('the Results dock opens on the first output and keeps a dragged height', async ({ page }) => {
  await openApp(page);
  // Fresh: the tab row alone, every tab still there to click.
  const fresh = await dock(page).boundingBox();
  expect(fresh!.height).toBeLessThanOrEqual(40);
  await expect(page.getByRole('button', { name: /^Execution Log/i })).toBeVisible();
  await expect(page.getByRole('button', { name: /^Runs/ })).toBeVisible();

  await importFile(page, fixture('tensor-chain.json'));
  await expect(canvasNodes(page)).toHaveCount(5);
  await runGraph(page);
  await expect.poll(async () => (await dock(page).boundingBox())!.height).toBe(160);

  // Drag the top edge up by 100px.
  const box = (await dock(page).boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2, box.y - 98, { steps: 5 });
  await page.mouse.up();
  await expect.poll(async () => (await dock(page).boundingBox())!.height).toBe(260);

  await page.reload();
  await expect(page.getByRole('button', { name: 'Run', exact: false }).first()).toBeVisible();
  await expect.poll(async () => (await dock(page).boundingBox())!.height).toBe(260);
});

test.describe('blank tab at 1280x720', () => {
  test.use({ viewport: { width: 1280, height: 720 } });

  test('the chip row scrolls with the wheel and keeps the chosen chip in view', async ({ page }) => {
    await page.addInitScript(() => {
      if (!sessionStorage.getItem('density-seeded')) {
        sessionStorage.setItem('density-seeded', '1');
        localStorage.setItem('codefyui.examples.mainTag', 'all');
      }
    });
    await openApp(page);
    const row = page.getByRole('tablist', { name: 'Example categories' });
    await expect(row).toBeVisible();
    const overflow = await row.evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(overflow).toBeGreaterThan(0);
    // One row: every chip on the same line.
    const tops = await row.getByRole('tab').evaluateAll((els) =>
      [...new Set(els.map((el) => Math.round(el.getBoundingClientRect().top)))]);
    expect(tops).toHaveLength(1);

    // A vertical wheel turn over the row scrolls it sideways.
    const rowBox = (await row.boundingBox())!;
    await page.mouse.move(rowBox.x + rowBox.width / 2, rowBox.y + rowBox.height / 2);
    await page.mouse.wheel(0, 200);
    await expect.poll(() => row.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0);
    await page.mouse.wheel(0, -1000);
    await expect.poll(() => row.evaluate((el) => el.scrollLeft)).toBe(0);

    // End selects the last chip, which scrolls into view.
    await row.getByRole('tab', { selected: true }).focus();
    await page.keyboard.press('End');
    const last = row.getByRole('tab').last();
    await expect(last).toHaveAttribute('aria-selected', 'true');
    await expect.poll(async () => {
      const [chip, strip] = [await last.boundingBox(), await row.boundingBox()];
      return chip!.x + chip!.width <= strip!.x + strip!.width + 0.5 && chip!.x >= strip!.x - 0.5;
    }).toBe(true);
  });
});

/* ── Round 6 (H7): three phase-5 leftovers ─────────────────────────────── */

/** The toolbar's rows: control centres more than 16px apart start a new one. */
async function toolbarRows(page: import('@playwright/test').Page) {
  return page.evaluate(() => {
    let el = document.querySelector('[data-tour="run"]');
    while (el && el.getBoundingClientRect().width < window.innerWidth - 2) el = el.parentElement;
    if (!el) return 0;
    const centres = [...el.querySelectorAll('button,select')]
      .filter((e) => e.getBoundingClientRect().width > 0)
      .map((e) => { const r = e.getBoundingClientRect(); return r.top + r.height / 2; })
      .sort((a, b) => a - b);
    let rows = centres.length ? 1 : 0;
    for (let i = 1; i < centres.length; i++) if (centres[i] - centres[i - 1] > 16) rows++;
    return rows;
  });
}

test.describe('13 inch, Large text', () => {
  test.use({ viewport: { width: 1470, height: 840 } });

  test('the English toolbar stays on one row and Custom Nodes moves into File', async ({ page }) => {
    await page.addInitScript(() => localStorage.setItem('codefyui-font-size', 'large'));
    await openApp(page);
    expect(await page.evaluate(() => document.documentElement.dataset.fontSize)).toBe('large');
    expect(await toolbarRows(page)).toBe(1);
    // Not in the row any more...
    const customNodes = page.getByRole('button', { name: /^Custom Nodes$/ });
    await expect(customNodes).toBeHidden();
    // ...but one click away, in the File menu.
    await page.getByRole('button', { name: /^File$/ }).click();
    await expect(customNodes).toBeVisible();
  });

  test('the stale-window banner sits below the toolbar', async ({ page }) => {
    await openApp(page);
    await page.evaluate(() => window.dispatchEvent(
      new CustomEvent('codefyui:project-changed', { detail: { projectId: null } })));
    const banner = page.getByTestId('project-stale-banner');
    await expect(banner).toBeVisible();
    const toolbarBottom = await page.evaluate(() => {
      let el = document.querySelector('[data-tour="run"]');
      while (el && el.getBoundingClientRect().width < window.innerWidth - 2) el = el.parentElement;
      return el!.getBoundingClientRect().bottom;
    });
    expect((await banner.boundingBox())!.y).toBeGreaterThanOrEqual(toolbarBottom);
  });
});

test.describe('1080p', () => {
  test.use({ viewport: { width: 1920, height: 970 } });

  test('the Template Gallery shows at least 20 whole cards', async ({ page }) => {
    await openApp(page);
    await page.getByRole('button', { name: /^Templates$/ }).first().click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    await expect.poll(() => dialog.evaluate((d) => {
      const cards = [...d.querySelectorAll('[class]')]
        .filter((e) => [...e.classList].some((c) => /^_?card_/.test(c)));
      let box = cards[0]?.parentElement ?? null;
      while (box && box !== d && !/auto|scroll/.test(getComputedStyle(box).overflowY)) box = box.parentElement;
      const b = (box ?? d).getBoundingClientRect();
      return cards.filter((e) => {
        const r = e.getBoundingClientRect();
        return r.height > 0 && r.top >= b.top - 0.5 && r.bottom <= b.bottom + 0.5;
      }).length;
    })).toBeGreaterThanOrEqual(20);
  });
});

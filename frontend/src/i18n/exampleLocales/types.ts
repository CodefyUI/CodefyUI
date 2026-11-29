/** Per-example translated copy, keyed by the `path` `/api/examples/list`
 * returns: `Model_Architecture/ConvNeXt-CNN` for a builtin, and
 * `plugin:<id>/<rest>` for one a plugin pack ships.
 *
 * An example's `name` stays in English in every locale: it is the handle
 * readers meet again in the docs, in `examples/` on disk, in `run_graph.py`
 * arguments and as the tab an example opens in. `title` is display only: the
 * card or row heading shows it, with the English name beside it as muted
 * secondary text so the two can still be matched.
 */
export interface ExampleTranslation {
  /** What the UI shows in place of the English name. The name itself stays
   * the handle (tab name, saved graph, docs); this is display only. */
  title?: string;
  description?: string;
}

export type ExampleTranslations = Record<string, ExampleTranslation>;

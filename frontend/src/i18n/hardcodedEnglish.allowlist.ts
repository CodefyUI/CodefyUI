/**
 * English that `hardcodedEnglish.test.ts` lets a component render without
 * `t()`. Keep each entry to one class of deliberate English and say why.
 * Entries are `file::text`, the file relative to `src/components`.
 */
export const HARDCODED_ENGLISH_ALLOWLIST: readonly string[] = [
  // Code, not prose: a TypeScript generic the JSX-text pattern catches.
  'Canvas/FlowCanvas.tsx::new WeakMap',
  // A CLI flag example the user types as is (STYLE.md section 3).
  'Workers/AddWorkerDialog.tsx::--devices cuda:0,cuda:1',
];

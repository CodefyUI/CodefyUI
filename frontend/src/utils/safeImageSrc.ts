/**
 * *value* when it is an image the browser can show without a request leaving
 * the page, else null.
 *
 * An image note's `noteContent` is written by the note's own file picker as a
 * `data:image/png` URL, but a graph file is untrusted: a note whose content is
 * `https://tracker.example/pixel.png?id=...` makes the editor fetch that URL
 * the moment the graph is opened, telling a third party who opened it, when,
 * and from which address, with no click. Only inline image data (and a
 * same-page `blob:` URL) is ever drawn.
 */
export function inlineImageSrc(value: string | null | undefined): string | null {
  if (typeof value !== 'string') return null;
  const src = value.trim();
  if (/^data:image\/[a-z0-9.+-]+[;,]/i.test(src)) return src;
  if (/^blob:/i.test(src)) return src;
  return null;
}

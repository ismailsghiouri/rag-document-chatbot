// Splits an answer into text and `[n]` citation markers, as `app/rag/citations.py` reads them.

export type AnswerSegment =
  | { kind: "text"; text: string }
  | { kind: "citation"; numbers: number[] };

// `[1]`, `[2][3]` (two matches), and the `[1, 2]` / `[1; 2]` variants models also produce.
const CITATION = /\[(\d+(?:\s*[,;]\s*\d+)*)\]/g;

export function splitCitations(text: string): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const index = match.index ?? 0;
    if (index > last) segments.push({ kind: "text", text: text.slice(last, index) });
    segments.push({
      kind: "citation",
      numbers: match[1].split(/[,;]/).map((n) => Number.parseInt(n.trim(), 10)),
    });
    last = index + match[0].length;
  }
  if (last < text.length) segments.push({ kind: "text", text: text.slice(last) });
  return segments;
}

/** "p. 4" or "p. 4–5", as the backend formats pages in the prompt. */
export function formatPages(start: number, end: number): string {
  return start === end ? `p. ${start}` : `p. ${start}–${end}`;
}

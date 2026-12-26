/**
 * Text normalization, sentence splitting, and word tokenization utilities.
 *
 * Design decision:
 * We split sentences on both line breaks and sentence-ending punctuation
 * (`.`, `!`, `?`). This keeps both newline-separated corpora (like the
 * repository's Python scripts) and regular punctuated paragraphs cleanly
 * separated so N-grams never cross sentence boundaries.
 */

// Matches any run of characters that are NOT Unicode letters, numbers,
// apostrophes, or hyphens. Using Unicode property escapes supports
// accented words and transliterated corpora cleanly.
const NON_TOKEN_CHARS = /[^\p{L}\p{N}'’-]+/gu;

// Strips stray apostrophes or hyphens at the edges of a token while keeping
// internal ones like "don't", "king's", or "well-known".
const EDGE_PUNCTUATION = /^['’-]+|['’-]+$/g;

// Splits paragraphs into separate sentences at line breaks or `.`, `!`, `?`.
const SENTENCE_BOUNDARY = /(?:\r?\n+|[.!?]+)/;

/**
 * Normalize a raw text fragment into an array of lowercase word tokens.
 *
 * @param {string} text - Raw sentence or prompt text.
 * @returns {string[]} Cleaned lowercase tokens with no empty strings.
 */
export function tokenizeText(text) {
  if (typeof text !== "string") {
    return [];
  }

  return text
    .toLowerCase()
    .replace(NON_TOKEN_CHARS, " ")
    .split(/\s+/)
    .map((token) => token.replace(EDGE_PUNCTUATION, ""))
    .filter((token) => token.length > 0);
}

/**
 * Split a raw corpus into normalized sentences without mixing tokens across
 * sentence boundaries.
 *
 * Short sentences (even 1-word lines) are preserved so corpus word/sentence
 * counts remain accurate. `ngram.js` explicitly counts and skips sentences
 * shorter than N when building N-grams.
 *
 * @param {string} rawText - Multi-line or punctuated training corpus.
 * @returns {string[][]} Array of sentences, each represented as token strings.
 */
export function normalizeAndSplitSentences(rawText) {
  if (typeof rawText !== "string") {
    return [];
  }

  return rawText
    .split(SENTENCE_BOUNDARY)
    .map((segment) => tokenizeText(segment))
    .filter((tokens) => tokens.length > 0);
}

/**
 * Compute summary statistics for a raw training corpus before training.
 *
 * @param {string} rawText - User-entered or built-in corpus text.
 * @returns {{
 *   sentences: string[][],
 *   totalSentences: number,
 *   totalWords: number,
 *   uniqueWords: number,
 *   vocabulary: string[],
 *   avgSentenceLength: number
 * }}
 */
export function analyzeCorpus(rawText) {
  const sentences = normalizeAndSplitSentences(rawText);
  const vocabSet = new Set();
  let totalWords = 0;

  for (const sentence of sentences) {
    totalWords += sentence.length;
    for (const word of sentence) {
      vocabSet.add(word);
    }
  }

  const vocabulary = Array.from(vocabSet).sort();
  const totalSentences = sentences.length;
  const avgSentenceLength = totalSentences > 0 ? totalWords / totalSentences : 0;

  return {
    sentences,
    totalSentences,
    totalWords,
    uniqueWords: vocabulary.length,
    vocabulary,
    avgSentenceLength,
  };
}

/**
 * N-Gram frequency table builder.
 *
 * Matches the mathematical convention used in `01_bigram.py`, `02_trigram.py`,
 * and `03_N_Gram.py`:
 *   - `n` is the total sequence length: (n - 1) context words + 1 target word.
 *   - Bigram  (n = 2): 1-word context
 *   - Trigram (n = 3): 2-word context
 *   - 4-Gram  (n = 4): 3-word context
 *   - 5-Gram  (n = 5): 4-word context
 *
 * Design decision:
 * Because normalized tokens never contain whitespace, joining context tokens
 * with a single space (`tokens.join(" ")`) creates a collision-free,
 * human-readable Map key.
 */

export const SUPPORTED_N_VALUES = [2, 3, 4, 5];

export const MODEL_LABELS = {
  2: "Bigram",
  3: "Trigram",
  4: "4-Gram",
  5: "5-Gram",
};

/**
 * Convert an array of context tokens into a canonical lookup key.
 *
 * @param {string[]} tokens
 * @returns {string}
 */
export function contextKey(tokens) {
  return tokens.join(" ");
}

/**
 * Human-friendly label for an N value.
 *
 * @param {number} n
 * @returns {string}
 */
export function getModelLabel(n) {
  return MODEL_LABELS[n] || `${n}-Gram`;
}

/**
 * Build an N-Gram count table strictly within sentence boundaries.
 *
 * @param {string[][]} sentences - Array of tokenized sentences.
 * @param {number} n - Sequence length (2, 3, 4, or 5).
 * @returns {{
 *   n: number,
 *   label: string,
 *   contextSize: number,
 *   counts: Map<string, Map<string, number>>,
 *   contextTotals: Map<string, number>,
 *   uniqueNGrams: number,
 *   totalNGrams: number,
 *   observedContexts: number,
 *   sentencesUsed: number,
 *   skippedShortSentences: number,
 *   totalSentences: number,
 *   totalWords: number,
 *   uniqueWords: number,
 *   topContexts: Array<{ key: string, tokens: string[], count: number, uniqueNext: number }>
 * }}
 */
export function buildNGramModel(sentences, n) {
  if (!Number.isInteger(n) || n < 2 || n > 5) {
    throw new RangeError(`Unsupported N-gram order: ${n}. Choose an integer from 2 to 5.`);
  }

  const contextSize = n - 1;
  const counts = new Map();
  const contextTotals = new Map();
  const vocabSet = new Set();

  let totalWords = 0;
  let totalNGrams = 0;
  let uniqueNGrams = 0;
  let sentencesUsed = 0;
  let skippedShortSentences = 0;

  // Each sentence is processed independently so the end of one sentence
  // is never paired with the beginning of the next sentence.
  for (const words of sentences) {
    totalWords += words.length;
    for (const word of words) {
      vocabSet.add(word);
    }

    if (words.length < n) {
      skippedShortSentences += 1;
      continue;
    }

    sentencesUsed += 1;

    for (let i = 0; i <= words.length - n; i += 1) {
      const ctxTokens = words.slice(i, i + contextSize);
      const target = words[i + contextSize];
      const key = contextKey(ctxTokens);

      let nextCounts = counts.get(key);
      if (!nextCounts) {
        nextCounts = new Map();
        counts.set(key, nextCounts);
      }

      const previousCount = nextCounts.get(target) || 0;
      if (previousCount === 0) {
        uniqueNGrams += 1;
      }

      nextCounts.set(target, previousCount + 1);
      contextTotals.set(key, (contextTotals.get(key) || 0) + 1);
      totalNGrams += 1;
    }
  }

  // Sort observed contexts by branching factor then frequency so suggested
  // chips showcase interesting probability distributions first.
  const topContexts = Array.from(counts.entries())
    .map(([key, nextCounts]) => ({
      key,
      tokens: key.split(" "),
      count: contextTotals.get(key) || 0,
      uniqueNext: nextCounts.size,
    }))
    .sort((a, b) => {
      if (b.uniqueNext !== a.uniqueNext) {
        return b.uniqueNext - a.uniqueNext;
      }
      if (b.count !== a.count) {
        return b.count - a.count;
      }
      return a.key.localeCompare(b.key);
    });

  return {
    n,
    label: getModelLabel(n),
    contextSize,
    counts,
    contextTotals,
    uniqueNGrams,
    totalNGrams,
    observedContexts: counts.size,
    sentencesUsed,
    skippedShortSentences,
    totalSentences: sentences.length,
    totalWords,
    uniqueWords: vocabSet.size,
    topContexts,
  };
}

/**
 * Build models for multiple N-gram orders from the same tokenized corpus.
 *
 * @param {string[][]} sentences
 * @param {number[]} [nValues]
 * @returns {Record<number, ReturnType<typeof buildNGramModel>>}
 */
export function buildAllModels(sentences, nValues = SUPPORTED_N_VALUES) {
  const models = {};
  for (const n of nValues) {
    models[n] = buildNGramModel(sentences, n);
  }
  return models;
}

/**
 * Probability calculation and multi-model comparison helpers.
 *
 * Formula:
 *   P(next word | context) = Count(context, next word) / Count(context)
 *
 * where `context` is the immediately preceding (N - 1) words within the
 * same sentence.
 */

import { contextKey, SUPPORTED_N_VALUES } from "./ngram.js";

/**
 * Format a floating-point probability as a clean percentage string.
 *
 * @param {number} probability - Value between 0 and 1.
 * @returns {string}
 */
export function formatPercent(probability) {
  return `${(probability * 100).toFixed(2)}%`;
}

/**
 * Look up the exact next-word probability distribution for a context.
 *
 * @param {ReturnType<import("./ngram.js").buildNGramModel>} model
 * @param {string[]} inputTokens - Normalized tokens supplied by the user.
 * @returns {{
 *   status: "empty" | "too_short" | "unseen" | "ok",
 *   n: number,
 *   contextSize: number,
 *   inputTokens: string[],
 *   contextTokens: string[],
 *   ignoredPrefix: string[],
 *   truncated: boolean,
 *   key: string,
 *   totalContextCount: number,
 *   candidates: Array<{
 *     word: string,
 *     count: number,
 *     probability: number,
 *     percentage: string,
 *     formula: string
 *   }>,
 *   probabilitySum: number,
 *   isValidSum: boolean,
 *   isDeterministic: boolean
 * }}
 */
export function getDistribution(model, inputTokens) {
  const tokens = Array.isArray(inputTokens) ? inputTokens : [];
  const { n, contextSize } = model;

  if (tokens.length === 0) {
    return {
      status: "empty",
      n,
      contextSize,
      inputTokens: [],
      contextTokens: [],
      ignoredPrefix: [],
      truncated: false,
      key: "",
      totalContextCount: 0,
      candidates: [],
      probabilitySum: 0,
      isValidSum: true,
      isDeterministic: false,
    };
  }

  if (tokens.length < contextSize) {
    return {
      status: "too_short",
      n,
      contextSize,
      inputTokens: tokens,
      contextTokens: tokens,
      ignoredPrefix: [],
      truncated: false,
      key: contextKey(tokens),
      totalContextCount: 0,
      candidates: [],
      probabilitySum: 0,
      isValidSum: true,
      isDeterministic: false,
    };
  }

  // When more than (N - 1) words are entered, an N-gram model only sees
  // the last (N - 1) words — we report the ignored prefix transparently.
  const truncated = tokens.length > contextSize;
  const contextTokens = tokens.slice(-contextSize);
  const ignoredPrefix = truncated ? tokens.slice(0, tokens.length - contextSize) : [];
  const key = contextKey(contextTokens);

  const nextCounts = model.counts.get(key);
  const totalContextCount = model.contextTotals.get(key) || 0;

  if (!nextCounts || totalContextCount === 0) {
    return {
      status: "unseen",
      n,
      contextSize,
      inputTokens: tokens,
      contextTokens,
      ignoredPrefix,
      truncated,
      key,
      totalContextCount: 0,
      candidates: [],
      probabilitySum: 0,
      isValidSum: true,
      isDeterministic: false,
    };
  }

  const candidates = Array.from(nextCounts.entries())
    .map(([word, count]) => {
      const probability = count / totalContextCount;
      const percentage = formatPercent(probability);
      return {
        word,
        count,
        probability,
        percentage,
        formula: `${count} / ${totalContextCount} = ${probability.toFixed(4)} (${percentage})`,
      };
    })
    .sort((a, b) => {
      if (b.probability !== a.probability) {
        return b.probability - a.probability;
      }
      return a.word.localeCompare(b.word);
    });

  const probabilitySum = candidates.reduce((sum, item) => sum + item.probability, 0);
  const isValidSum = Math.abs(probabilitySum - 1.0) < 1e-9;

  return {
    status: "ok",
    n,
    contextSize,
    inputTokens: tokens,
    contextTokens,
    ignoredPrefix,
    truncated,
    key,
    totalContextCount,
    candidates,
    probabilitySum,
    isValidSum,
    isDeterministic: candidates.length === 1,
  };
}

/**
 * Compare Bigram, Trigram, 4-Gram, and 5-Gram models on the same probe text.
 *
 * @param {Record<number, ReturnType<import("./ngram.js").buildNGramModel>>} modelsByN
 * @param {string[]} inputTokens
 * @returns {{
 *   rows: Array<{
 *     n: number,
 *     label: string,
 *     contextSize: number,
 *     uniqueNGrams: number,
 *     totalNGrams: number,
 *     observedContexts: number,
 *     skippedShortSentences: number,
 *     distribution: ReturnType<typeof getDistribution>,
 *     topCandidate: object | null
 *   }>,
 *   insight: string
 * }}
 */
export function compareModels(modelsByN, inputTokens) {
  const rows = SUPPORTED_N_VALUES.filter((n) => Boolean(modelsByN[n])).map((n) => {
    const model = modelsByN[n];
    const distribution = getDistribution(model, inputTokens);
    return {
      n,
      label: model.label,
      contextSize: model.contextSize,
      uniqueNGrams: model.uniqueNGrams,
      totalNGrams: model.totalNGrams,
      observedContexts: model.observedContexts,
      skippedShortSentences: model.skippedShortSentences,
      distribution,
      topCandidate: distribution.candidates[0] || null,
    };
  });

  const insight = buildComparisonInsight(rows, inputTokens);
  return { rows, insight };
}

function buildComparisonInsight(rows, inputTokens) {
  if (rows.length === 0) {
    return "Train the models to compare context sizes.";
  }

  if (inputTokens.length === 0) {
    return "Enter a probe phrase (or click an example context) to compare how each model predicts the next word.";
  }

  const matched = rows.filter((row) => row.distribution.status === "ok" && row.topCandidate);
  const unseen = rows.filter((row) => row.distribution.status === "unseen");
  const tooShort = rows.filter((row) => row.distribution.status === "too_short");

  if (matched.length === 0) {
    if (unseen.length > 0) {
      return "None of the models observed this exact context in the training corpus. Try a shorter phrase or a sequence that appears directly in your corpus.";
    }
    return "The probe phrase is too short for the models. Enter at least one word for Bigram, two for Trigram, etc.";
  }

  const parts = [];
  const smallest = matched[0];
  const largest = matched[matched.length - 1];

  if (matched.length >= 2) {
    const probDelta = largest.topCandidate.probability - smallest.topCandidate.probability;
    const direction =
      Math.abs(probDelta) < 0.005
        ? "keeps nearly the same top probability"
        : probDelta > 0
          ? `raises the top probability by ${formatPercent(probDelta)}`
          : `lowers the top probability by ${formatPercent(Math.abs(probDelta))}`;

    parts.push(
      `Moving from ${smallest.label} (${smallest.contextSize}-word context) to ${largest.label} (${largest.contextSize}-word context) ${direction}: ` +
        `"${smallest.topCandidate.word}" at ${smallest.topCandidate.percentage} (${smallest.distribution.candidates.length} option${smallest.distribution.candidates.length === 1 ? "" : "s"}) ` +
        `vs. "${largest.topCandidate.word}" at ${largest.topCandidate.percentage} (${largest.distribution.candidates.length} option${largest.distribution.candidates.length === 1 ? "" : "s"}).`,
    );
  } else {
    parts.push(
      `${smallest.label} predicts "${smallest.topCandidate.word}" at ${smallest.topCandidate.percentage} based on "${smallest.distribution.key}" (${smallest.distribution.candidates.length} candidate${smallest.distribution.candidates.length === 1 ? "" : "s"}).`,
    );
  }

  if (unseen.length > 0) {
    const names = unseen.map((row) => row.label).join(", ");
    parts.push(
      `${names} had never seen the longer context in the corpus (the unseen-context / sparsity problem).`,
    );
  }

  if (tooShort.length > 0) {
    const names = tooShort.map((row) => row.label).join(", ");
    parts.push(
      `Add more words to probe ${names} (each needs N−1 words of context).`,
    );
  }

  return parts.join(" ");
}

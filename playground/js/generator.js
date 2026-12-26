/**
 * Autoregressive next-word sampling for N-Gram models.
 *
 * Important correctness rule:
 * When the generator reaches a context that never appeared in the training
 * corpus, it stops immediately and reports `stoppedReason: "unseen_context"`.
 * It never invents or randomly falls back to unrelated vocabulary words.
 */

import { getDistribution } from "./probability.js";
import { tokenizeText } from "./tokenizer.js";

export const MIN_GENERATION_LENGTH = 1;
export const MAX_GENERATION_LENGTH = 50;

/**
 * Deterministic pseudo-random generator (Mulberry32) used in automated tests
 * so weighted sampling behavior can be verified reproducibly.
 *
 * @param {number} seed
 * @returns {() => number} Function returning floats in [0, 1).
 */
export function createSeededRng(seed = 42) {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Sample one candidate word according to exact probability weights.
 *
 * @param {Array<{ word: string, probability: number }>} candidates
 * @param {() => number} rng
 * @returns {object}
 */
function weightedSample(candidates, rng) {
  const threshold = rng();
  let cumulative = 0;

  for (const candidate of candidates) {
    cumulative += candidate.probability;
    if (threshold < cumulative) {
      return candidate;
    }
  }

  // Floating-point safeguard when threshold is extremely close to 1.0.
  return candidates[candidates.length - 1];
}

/**
 * Generate text sequentially using the trained N-Gram model.
 *
 * @param {ReturnType<import("./ngram.js").buildNGramModel>} model
 * @param {string} promptText - Raw starting prompt entered by the user.
 * @param {number} requestedLength - Number of new words to attempt to generate.
 * @param {() => number} [rng] - Optional RNG returning values in [0, 1).
 * @returns {{
 *   ok: boolean,
 *   error?: string,
 *   promptTokens: string[],
 *   generatedWords: string[],
 *   fullText: string,
 *   requestedLength: number,
 *   stoppedReason: "completed" | "unseen_context" | "error",
 *   unseenContext: string[] | null,
 *   steps: Array<{
 *     step: number,
 *     context: string[],
 *     chosenWord: string,
 *     count: number,
 *     contextTotal: number,
 *     probability: number,
 *     percentage: string,
 *     candidateCount: number
 *   }>
 * }}
 */
export function generateText(model, promptText, requestedLength, rng = Math.random) {
  const lengthNum = Number(requestedLength);
  if (
    !Number.isInteger(lengthNum) ||
    lengthNum < MIN_GENERATION_LENGTH ||
    lengthNum > MAX_GENERATION_LENGTH
  ) {
    return {
      ok: false,
      error: `Generation length must be a whole number between ${MIN_GENERATION_LENGTH} and ${MAX_GENERATION_LENGTH}.`,
      promptTokens: [],
      generatedWords: [],
      fullText: "",
      requestedLength: lengthNum,
      stoppedReason: "error",
      unseenContext: null,
      steps: [],
    };
  }

  if (!model || model.totalNGrams === 0) {
    return {
      ok: false,
      error: `The ${model ? model.label : "selected"} model has no learned N-grams to generate from. Add longer sentences and retrain.`,
      promptTokens: [],
      generatedWords: [],
      fullText: "",
      requestedLength: lengthNum,
      stoppedReason: "error",
      unseenContext: null,
      steps: [],
    };
  }

  const promptTokens = tokenizeText(promptText);
  if (promptTokens.length === 0) {
    return {
      ok: false,
      error: `Enter a starting prompt with at least ${model.contextSize} word${model.contextSize === 1 ? "" : "s"} for the ${model.label} model.`,
      promptTokens: [],
      generatedWords: [],
      fullText: "",
      requestedLength: lengthNum,
      stoppedReason: "error",
      unseenContext: null,
      steps: [],
    };
  }

  if (promptTokens.length < model.contextSize) {
    return {
      ok: false,
      error: `The ${model.label} (N=${model.n}) model needs at least ${model.contextSize} starting word${model.contextSize === 1 ? "" : "s"}, but your prompt has ${promptTokens.length}.`,
      promptTokens,
      generatedWords: [],
      fullText: promptTokens.join(" "),
      requestedLength: lengthNum,
      stoppedReason: "error",
      unseenContext: null,
      steps: [],
    };
  }

  const output = [...promptTokens];
  const generatedWords = [];
  const steps = [];
  let stoppedReason = "completed";
  let unseenContext = null;

  for (let step = 1; step <= lengthNum; step += 1) {
    const context = output.slice(-model.contextSize);
    const distribution = getDistribution(model, context);

    if (distribution.status !== "ok" || distribution.candidates.length === 0) {
      // Stop explicitly rather than hallucinating an unseen transition.
      stoppedReason = "unseen_context";
      unseenContext = context;
      break;
    }

    const chosen = weightedSample(distribution.candidates, rng);
    output.push(chosen.word);
    generatedWords.push(chosen.word);

    steps.push({
      step,
      context,
      chosenWord: chosen.word,
      count: chosen.count,
      contextTotal: distribution.totalContextCount,
      probability: chosen.probability,
      percentage: chosen.percentage,
      candidateCount: distribution.candidates.length,
    });
  }

  return {
    ok: true,
    promptTokens,
    generatedWords,
    fullText: output.join(" "),
    requestedLength: lengthNum,
    stoppedReason,
    unseenContext,
    steps,
  };
}

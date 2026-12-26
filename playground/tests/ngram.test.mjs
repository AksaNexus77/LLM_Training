/**
 * Zero-dependency automated tests for the N-Gram Language Model Playground.
 * Run with: node --test playground/tests/ngram.test.mjs
 */

import assert from "node:assert/strict";
import test from "node:test";

import { BUILTIN_CORPORA, getCorpusById } from "../js/corpora.js";
import { createSeededRng, generateText } from "../js/generator.js";
import { buildAllModels, buildNGramModel, SUPPORTED_N_VALUES } from "../js/ngram.js";
import { compareModels, getDistribution } from "../js/probability.js";
import { analyzeCorpus, normalizeAndSplitSentences, tokenizeText } from "../js/tokenizer.js";

test("tokenizer handles empty input, punctuation, contractions, and CRLF", () => {
  assert.deepEqual(tokenizeText(""), []);
  assert.deepEqual(tokenizeText("   ,,, !!! ???  "), []);
  assert.deepEqual(tokenizeText("The King's dog, \"well-known\"!"), [
    "the",
    "king's",
    "dog",
    "well-known",
  ]);

  const sentences = normalizeAndSplitSentences("Hello, world!\r\nHow are you? Fine.");
  assert.deepEqual(sentences, [
    ["hello", "world"],
    ["how", "are", "you"],
    ["fine"],
  ]);
});

test("analyzeCorpus preserves short sentences and computes exact counts", () => {
  const analysis = analyzeCorpus("one.\ntwo three\nfour five six.");
  assert.equal(analysis.totalSentences, 3);
  assert.equal(analysis.totalWords, 6);
  assert.equal(analysis.uniqueWords, 6);
  assert.equal(analysis.avgSentenceLength, 2);
});

test("N-gram builder strictly respects sentence boundaries", () => {
  const sentences = normalizeAndSplitSentences("the king loved\nthe queen walked");
  const bigram = buildNGramModel(sentences, 2);

  // "loved" ends sentence 1 and "the" starts sentence 2, so ("loved", "the") MUST NOT exist.
  assert.equal(bigram.counts.has("loved"), false);
  assert.equal(bigram.counts.has("walked"), false);
  assert.equal(bigram.totalNGrams, 4); // (the,king), (king,loved), (the,queen), (queen,walked)

  const trigram = buildNGramModel(sentences, 3);
  assert.equal(trigram.totalNGrams, 2); // (the,king,loved), (the,queen,walked)
  assert.equal(trigram.skippedShortSentences, 0);

  const fiveGram = buildNGramModel(sentences, 5);
  assert.equal(fiveGram.totalNGrams, 0);
  assert.equal(fiveGram.skippedShortSentences, 2);
});

test("manual probability verification on 02_trigram.py corpus", () => {
  const corpus = [
    "the king loved the queen",
    "the queen loved the king",
    "the king loved the garden",
  ].join("\n");

  const { sentences } = analyzeCorpus(corpus);
  const bigram = buildNGramModel(sentences, 2);
  const trigram = buildNGramModel(sentences, 3);

  const afterThe = getDistribution(bigram, ["the"]);
  assert.equal(afterThe.status, "ok");
  assert.equal(afterThe.totalContextCount, 6);
  assert.equal(afterThe.candidates[0].word, "king");
  assert.equal(afterThe.candidates[0].count, 3);
  assert.equal(afterThe.candidates[0].probability, 0.5);
  assert.equal(afterThe.isValidSum, true);

  const afterTheKing = getDistribution(trigram, ["the", "king"]);
  assert.equal(afterTheKing.status, "ok");
  assert.equal(afterTheKing.isDeterministic, true);
  assert.equal(afterTheKing.candidates[0].word, "loved");
  assert.equal(afterTheKing.candidates[0].probability, 1.0);
});

test("every observed context probability distribution sums to 1.0 across all built-in corpora and N=2..5", () => {
  for (const corpus of BUILTIN_CORPORA) {
    const { sentences } = analyzeCorpus(corpus.text);
    const models = buildAllModels(sentences, SUPPORTED_N_VALUES);

    for (const n of SUPPORTED_N_VALUES) {
      const model = models[n];
      for (const key of model.counts.keys()) {
        const dist = getDistribution(model, key.split(" "));
        assert.equal(dist.status, "ok");
        assert.ok(
          Math.abs(dist.probabilitySum - 1.0) < 1e-9,
          `Corpus ${corpus.id}, N=${n}, context="${key}" summed to ${dist.probabilitySum}`,
        );
        // Verify sorted descending by probability.
        for (let i = 1; i < dist.candidates.length; i += 1) {
          assert.ok(dist.candidates[i - 1].probability >= dist.candidates[i].probability);
        }
      }
    }
  }
});

test("getDistribution handles empty, too_short, truncated, and unseen contexts", () => {
  const royal = getCorpusById("royal");
  const { sentences } = analyzeCorpus(royal.text);
  const trigram = buildNGramModel(sentences, 3);

  assert.equal(getDistribution(trigram, []).status, "empty");
  assert.equal(getDistribution(trigram, ["the"]).status, "too_short");
  assert.equal(getDistribution(trigram, ["purple", "unicorn"]).status, "unseen");

  const truncated = getDistribution(trigram, ["walked", "in", "the", "royal"]);
  assert.equal(truncated.status, "ok");
  assert.equal(truncated.truncated, true);
  assert.deepEqual(truncated.ignoredPrefix, ["walked", "in"]);
  assert.deepEqual(truncated.contextTokens, ["the", "royal"]);
  assert.equal(truncated.candidates[0].word, "garden");
});

test("royal corpus matches 03_N_Gram.py distributions exactly", () => {
  const royal = getCorpusById("royal");
  const { sentences } = analyzeCorpus(royal.text);
  const models = buildAllModels(sentences, [2, 3, 4, 5]);

  const five = getDistribution(models[5], ["in", "the", "royal", "garden"]);
  assert.equal(five.status, "ok");
  assert.equal(five.totalContextCount, 2);
  assert.deepEqual(
    five.candidates.map((c) => [c.word, c.count, c.probability]),
    [
      ["every", 1, 0.5],
      ["together", 1, 0.5],
    ],
  );
});

test("generateText validates inputs, produces reproducible output, and stops on unseen contexts", () => {
  const royal = getCorpusById("royal");
  const { sentences } = analyzeCorpus(royal.text);
  const models = buildAllModels(sentences, [2, 3, 4, 5]);

  // Invalid lengths
  assert.equal(generateText(models[2], "the", 0).ok, false);
  assert.equal(generateText(models[2], "the", -3).ok, false);
  assert.equal(generateText(models[2], "the", 51).ok, false);
  assert.equal(generateText(models[2], "the", 2.5).ok, false);
  assert.equal(generateText(models[2], "the", NaN).ok, false);

  // Empty & too short prompts
  assert.equal(generateText(models[2], "", 5).ok, false);
  assert.equal(generateText(models[3], "the", 5).ok, false);

  // Reproducibility with seeded RNG
  const a = generateText(models[2], "the", 6, createSeededRng(123));
  const b = generateText(models[2], "the", 6, createSeededRng(123));
  assert.equal(a.ok, true);
  assert.deepEqual(a.generatedWords, b.generatedWords);
  assert.equal(a.steps.length, a.generatedWords.length);

  // Explicit stop on unseen context (no silent random fallback)
  const unseen = generateText(models[3], "unknown phrase", 5, createSeededRng(1));
  assert.equal(unseen.ok, true);
  assert.equal(unseen.generatedWords.length, 0);
  assert.equal(unseen.stoppedReason, "unseen_context");
  assert.deepEqual(unseen.unseenContext, ["unknown", "phrase"]);

  // Stop mid-generation when hitting sentence-ending dead end ("dearly" in royal corpus)
  const deadEnd = generateText(models[5], "queen loved the king", 5, createSeededRng(42));
  assert.equal(deadEnd.ok, true);
  assert.equal(deadEnd.generatedWords[0], "dearly");
  assert.equal(deadEnd.generatedWords.length, 1);
  assert.equal(deadEnd.stoppedReason, "unseen_context");
});

test("compareModels returns ordered rows and dynamic insights", () => {
  const royal = getCorpusById("royal");
  const { sentences } = analyzeCorpus(royal.text);
  const models = buildAllModels(sentences, [2, 3, 4, 5]);

  const result = compareModels(models, ["in", "the", "royal", "garden"]);
  assert.equal(result.rows.length, 4);
  assert.deepEqual(
    result.rows.map((r) => r.n),
    [2, 3, 4, 5],
  );
  assert.ok(result.insight.length > 0);
  assert.equal(result.rows[3].distribution.status, "ok");

  const unseenProbe = compareModels(models, ["quantum", "coffee", "maker", "now"]);
  assert.ok(unseenProbe.rows.every((r) => r.distribution.status === "unseen"));
  assert.match(unseenProbe.insight, /None of the models/);
});

test("buildNGramModel rejects unsupported N values", () => {
  assert.throws(() => buildNGramModel([], 1), RangeError);
  assert.throws(() => buildNGramModel([], 6), RangeError);
  assert.throws(() => buildNGramModel([], 2.5), RangeError);
});

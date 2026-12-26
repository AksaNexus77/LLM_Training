/**
 * Built-in example corpora for the N-Gram Language Model Playground.
 *
 * The default "royal" corpus mirrors the exact 7 sentences used in
 * `03_N_Gram.py` at the repository root so learners can compare the Python
 * script output directly with the browser playground.
 */

export const DEFAULT_CORPUS_ID = "royal";

export const BUILTIN_CORPORA = [
  {
    id: "royal",
    label: "Royal Court (from 03_N_Gram.py)",
    description:
      "The 7-sentence corpus from the repository's 03_N_Gram.py script. Ideal for comparing Bigram through 5-Gram predictions side by side.",
    defaultPrompt: "the king",
    text: [
      "the king loved playing cricket in the royal garden every evening",
      "the queen loved playing chess in the grand palace every afternoon",
      "the king and the queen walked in the royal garden together",
      "the people loved the king because the king loved the people",
      "the king loved the queen and the queen loved the king dearly",
      "the royal garden was beautiful in the evening light",
      "the grand palace had a chess room where the queen played every day",
    ].join("\n"),
  },
  {
    id: "routines",
    label: "Daily Routines (12 sentences)",
    description:
      "Short everyday sentences with overlapping phrasing so Trigram and 4-Gram contexts show clear probability shifts.",
    defaultPrompt: "in the morning",
    text: [
      "in the morning i drink tea in the kitchen.",
      "in the morning i read a book by the window.",
      "in the morning she walks in the quiet park.",
      "in the afternoon i write code at my desk.",
      "in the afternoon she meets her friends at the cafe.",
      "in the evening i cook dinner in the kitchen.",
      "in the evening we walk in the quiet park.",
      "before dinner i drink tea and read a short article.",
      "after dinner we drink tea by the window.",
      "on weekends she walks in the quiet park every morning.",
      "on weekends i read a book at the cafe.",
      "at night the quiet park is calm and dark.",
    ].join("\n"),
  },
  {
    id: "nlp_notes",
    label: "Language Modeling Notes (10 sentences)",
    description:
      "A compact NLP-themed corpus demonstrating repeated technical phrases and longer context sparsity.",
    defaultPrompt: "a language model",
    text: [
      "a language model predicts the next word from previous words.",
      "a bigram model uses only one previous word as context.",
      "a trigram model uses two previous words as context.",
      "a language model learns probabilities from a training corpus.",
      "larger context windows capture more meaning from the text.",
      "larger context windows also create more unseen contexts.",
      "when the context is unseen the model cannot predict reliably.",
      "counting pairs of words is fast and easy to inspect.",
      "counting longer sequences requires a much larger training corpus.",
      "modern language models replace count tables with neural networks.",
    ].join("\n"),
  },
];

export function getCorpusById(id) {
  return BUILTIN_CORPORA.find((corpus) => corpus.id === id) || BUILTIN_CORPORA[0];
}

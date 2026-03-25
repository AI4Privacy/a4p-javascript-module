import { AutoTokenizer, AutoModelForTokenClassification } from "@huggingface/transformers";

const MODEL_ENGLISH =
  "ai4privacy/llama-ai4privacy-english-anonymiser-openpii";
const MODEL_MULTILINGUAL =
  "ai4privacy/llama-ai4privacy-multilingual-anonymiser-openpii";
const MODEL_CATEGORICAL =
  "ai4privacy/llama-ai4privacy-multilingual-categorical-anonymiser-openpii";

const _cache = {};
let _disclaimerShown = false;

export async function getModelAndTokenizer({
  multilingual = false,
  classifyPii = false,
} = {}) {
  let modelKey, modelName;

  if (classifyPii) {
    modelKey = "categorical";
    modelName = MODEL_CATEGORICAL;
  } else if (multilingual) {
    modelKey = "multilingual";
    modelName = MODEL_MULTILINGUAL;
  } else {
    modelKey = "english";
    modelName = MODEL_ENGLISH;
  }

  if (_cache[modelKey]) return _cache[modelKey];

  if (!_disclaimerShown) {
    console.log(`
====================================================================================
[ai4privacy] Disclaimer:
AI4Privacy is trained on the world's largest open-source privacy dataset.
For production use, please evaluate results carefully. For assistance, contact
us at https://ai4privacy.com or email support@ai4privacy.com.
====================================================================================
`);
    _disclaimerShown = true;
  }

  console.log(`\n[ai4privacy] Loading model: ${modelName}...`);

  const [model, tokenizer] = await Promise.all([
    AutoModelForTokenClassification.from_pretrained(modelName),
    AutoTokenizer.from_pretrained(modelName),
  ]);

  _cache[modelKey] = { model, tokenizer };
  return _cache[modelKey];
}

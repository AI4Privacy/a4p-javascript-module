import { Tensor, softmax } from "@huggingface/transformers";
import { getModelAndTokenizer } from "./modelRunner.js";

const PUNCT_TIGHT = new Set('.,;:!?()[]{}"\'/\\@#$%^&*+=<>|~`');
const SHORT_LABELS = new Set([
  "SEX", "CURRENCY", "BLOODTYPE", "TITLE", "ORDINALDIRECTION", "AGE", "PIN",
]);
const LABEL_MERGES = { GENDER: "SEX" };

// 1. Sliding window inference
async function getSlidingWindowLogits(text, model, tokenizer, window = 512, stride = 256) {
  const encoding = await tokenizer(text, {
    return_tensors: "np",
    truncation: false,
    return_offsets_mapping: true,
  });

  const inputIds = encoding.input_ids.data;
  const offsets = encoding.offset_mapping.data;
  const seqLen = encoding.input_ids.dims[1];
  const numLabels = model.config.id2label ? Object.keys(model.config.id2label).length : model.config.num_labels;

  // Build offsets array of [start, end] pairs
  const offsetPairs = [];
  for (let i = 0; i < seqLen; i++) {
    offsetPairs.push([Number(offsets[i * 2]), Number(offsets[i * 2 + 1])]);
  }

  if (seqLen <= window) {
    const enc = await tokenizer(text, {
      return_tensors: "np",
      truncation: true,
      max_length: window,
      return_offsets_mapping: true,
    });
    const offs = enc.offset_mapping;
    delete enc.offset_mapping;
    const output = await model(enc);
    const logitsData = output.logits.data;
    const actualLen = output.logits.dims[1];

    const offPairs = [];
    for (let i = 0; i < actualLen; i++) {
      offPairs.push([Number(offs.data[i * 2]), Number(offs.data[i * 2 + 1])]);
    }

    // Return as 2D array for easier processing
    const logits2D = [];
    for (let i = 0; i < actualLen; i++) {
      const row = [];
      for (let j = 0; j < numLabels; j++) {
        row.push(logitsData[i * numLabels + j]);
      }
      logits2D.push(row);
    }
    return { logits: logits2D, offsets: offPairs, numLabels };
  }

  // Sliding window for long texts
  const logitSums = new Float32Array(seqLen * numLabels);
  const logitCounts = new Float32Array(seqLen);

  for (let startIdx = 0; startIdx < seqLen; startIdx += stride) {
    const endIdx = Math.min(startIdx + window, seqLen);
    const chunkLen = endIdx - startIdx;

    const chunkIds = new BigInt64Array(chunkLen);
    for (let i = 0; i < chunkLen; i++) {
      chunkIds[i] = inputIds[startIdx + i];
    }

    const chunkInput = {
      input_ids: new Tensor("int64", chunkIds, [1, chunkLen]),
      attention_mask: new Tensor("int64", new BigInt64Array(chunkLen).fill(1n), [1, chunkLen]),
    };

    const output = await model(chunkInput);
    const chunkLogits = output.logits.data;

    for (let i = 0; i < chunkLen; i++) {
      const pos = startIdx + i;
      for (let j = 0; j < numLabels; j++) {
        logitSums[pos * numLabels + j] += chunkLogits[i * numLabels + j];
      }
      logitCounts[pos] += 1;
    }

    if (endIdx >= seqLen) break;
  }

  const logits2D = [];
  for (let i = 0; i < seqLen; i++) {
    const row = [];
    const count = Math.max(logitCounts[i], 1);
    for (let j = 0; j < numLabels; j++) {
      row.push(logitSums[i * numLabels + j] / count);
    }
    logits2D.push(row);
  }

  return { logits: logits2D, offsets: offsetPairs, numLabels };
}

// 2. Smart anti-O bias
function applyAntiOBias(logits, id2label, minConcentration = 0.4, minProb = 0.001) {
  const oIdx = parseInt(
    Object.entries(id2label).find(([, v]) => v === "O")?.[0] ?? "-1"
  );
  if (oIdx < 0) return logits;

  return logits.map((row) => {
    const newRow = [...row];
    // softmax
    const maxVal = Math.max(...row);
    const exps = row.map((v) => Math.exp(v - maxVal));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((v) => v / sumExps);

    const predIdx = row.indexOf(Math.max(...row));
    if (predIdx !== oIdx) return newRow;

    const oProb = probs[oIdx];
    const nonOTotal = 1.0 - oProb;
    if (nonOTotal < 1e-6) return newRow;

    let topNonOProb = 0;
    for (let i = 0; i < probs.length; i++) {
      if (i !== oIdx && probs[i] > topNonOProb) topNonOProb = probs[i];
    }

    const concentration = topNonOProb / nonOTotal;
    if (concentration >= minConcentration && topNonOProb >= minProb) {
      newRow[oIdx] = -Infinity;
    }
    return newRow;
  });
}

// 3. B/I disagreement fix
function fixBIDisagreement(logits, offsets, id2label) {
  const predIds = logits.map((row) => row.indexOf(Math.max(...row)));
  const fixed = [...predIds];

  let i = 0;
  while (i < predIds.length) {
    const [s, e] = offsets[i];
    if (s === e) { i++; continue; }
    const tag = id2label[predIds[i]] || "O";
    if (!tag.startsWith("B-")) { i++; continue; }

    const bLabel = tag.slice(2);
    let j = i + 1;
    const iLabels = [];
    while (j < predIds.length) {
      const [sj, ej] = offsets[j];
      if (sj === ej) { j++; continue; }
      const jtag = id2label[predIds[j]] || "O";
      if (jtag.startsWith("I-")) {
        iLabels.push(jtag.slice(2));
        j++;
      } else break;
    }

    if (iLabels.length >= 2) {
      const counts = {};
      for (const l of iLabels) counts[l] = (counts[l] || 0) + 1;
      const [dominantLabel, dominantCount] = Object.entries(counts).sort(
        (a, b) => b[1] - a[1]
      )[0];
      if (dominantCount >= iLabels.length * 0.6 && dominantLabel !== bLabel) {
        const bTarget = `B-${dominantLabel}`;
        const bId = Object.entries(id2label).find(([, v]) => v === bTarget)?.[0];
        if (bId != null) fixed[i] = parseInt(bId);
      }
    }
    i = j > i ? j : i + 1;
  }
  return fixed;
}

// 4. BIO decode with I-means-continue
function decodeBIO(logits, offsets, id2label) {
  const fixedPredIds = fixBIDisagreement(logits, offsets, id2label);
  const spans = [];
  let currentLabel = null;
  let currentStart = 0, currentEnd = 0, currentScore = 0;

  for (let i = 0; i < offsets.length; i++) {
    const [start, end] = offsets[i];
    if (start === end) continue;

    const predId = fixedPredIds[i];
    const tag = id2label[predId] || "O";

    // softmax for score
    const row = logits[i];
    const maxVal = Math.max(...row);
    const exps = row.map((v) => Math.exp(v - maxVal));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    const score = exps[predId] / sumExps;

    if (tag.startsWith("B-")) {
      if (currentLabel) {
        spans.push([currentStart, currentEnd, currentLabel, currentScore]);
      }
      currentLabel = tag.slice(2);
      currentStart = start;
      currentEnd = end;
      currentScore = score;
    } else if (tag.startsWith("I-") && currentLabel) {
      currentEnd = end;
      currentScore = Math.max(currentScore, score);
    } else {
      if (currentLabel) {
        spans.push([currentStart, currentEnd, currentLabel, currentScore]);
      }
      currentLabel = null;
    }
  }
  if (currentLabel) {
    spans.push([currentStart, currentEnd, currentLabel, currentScore]);
  }
  return spans;
}

// 5-9. Post-processing
function postprocess(spans, text) {
  let result = [];
  for (let [start, end, label, score] of spans) {
    while (start < end && /\s/.test(text[start])) start++;
    if (start >= end) continue;
    // 5. Left expand to word boundary
    while (start > 0 && !/\s/.test(text[start - 1]) && !PUNCT_TIGHT.has(text[start - 1])) {
      start--;
    }
    // 6. Short label trim
    if (SHORT_LABELS.has(label)) {
      const stopChars = label === "BLOODTYPE"
        ? new Set([...PUNCT_TIGHT].filter((c) => c !== "+" && c !== "-"))
        : PUNCT_TIGHT;
      let wordEnd = start;
      while (wordEnd < text.length && !/\s/.test(text[wordEnd]) && !stopChars.has(text[wordEnd])) {
        wordEnd++;
      }
      end = wordEnd;
    }
    // 7. Label merge
    label = LABEL_MERGES[label] || label;
    result.push([start, end, label, score]);
  }

  // 8. Right-trim trailing punctuation
  let result2 = [];
  for (let [start, end, label, score] of result) {
    if (label !== "BLOODTYPE") {
      while (end > start && (PUNCT_TIGHT.has(text[end - 1]) || /\s/.test(text[end - 1]))) {
        end--;
      }
    }
    if (end > start) result2.push([start, end, label, score]);
  }
  result = result2;

  // 9. Dedup overlapping spans
  const sorted = result.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const deduped = [];
  for (const s of sorted) {
    if (deduped.length && s[0] < deduped[deduped.length - 1][1] && s[2] === deduped[deduped.length - 1][2]) {
      const last = deduped[deduped.length - 1];
      deduped[deduped.length - 1] = [last[0], Math.max(last[1], s[1]), s[2], Math.max(last[3], s[3])];
    } else if (deduped.length && s[0] < deduped[deduped.length - 1][1]) {
      // overlapping different label — keep first
    } else {
      deduped.push(s);
    }
  }
  return deduped;
}

// Legacy: token predictions for non-BIO models
async function getTokenPredictions(texts, model, tokenizer) {
  const oLabelId = model.config.label2id?.O;
  const id2label = {};
  for (const [k, v] of Object.entries(model.config.id2label || {})) {
    id2label[parseInt(k)] = v;
  }

  const inputs = await tokenizer(texts, {
    return_tensors: "np",
    padding: true,
    truncation: true,
    return_offsets_mapping: true,
  });

  const offsets = inputs.offset_mapping;
  delete inputs.offset_mapping;

  const output = await model(inputs);
  const logitsData = output.logits.data;
  const [batchSize, seqLen, numLabels] = output.logits.dims;

  const results = [];
  for (let i = 0; i < texts.length; i++) {
    const tokPreds = [];
    for (let j = 0; j < seqLen; j++) {
      const offStart = Number(offsets.data[(i * seqLen + j) * 2]);
      const offEnd = Number(offsets.data[(i * seqLen + j) * 2 + 1]);
      if (offStart === offEnd) continue;

      const base = (i * seqLen + j) * numLabels;
      const row = [];
      for (let k = 0; k < numLabels; k++) row.push(logitsData[base + k]);

      // softmax
      const maxVal = Math.max(...row);
      const exps = row.map((v) => Math.exp(v - maxVal));
      const sumExps = exps.reduce((a, b) => a + b, 0);
      const probs = exps.map((v) => v / sumExps);

      let topPredId = probs.indexOf(Math.max(...probs));
      let finalPredId = topPredId;

      if (oLabelId != null && topPredId === oLabelId) {
        const probsCopy = [...probs];
        probsCopy[oLabelId] = -1;
        finalPredId = probsCopy.indexOf(Math.max(...probsCopy));
      }

      tokPreds.push({
        start: offStart,
        end: offEnd,
        predictedLabel: id2label[finalPredId] || "O",
        predictedScore: probs[finalPredId],
      });
    }
    results.push(tokPreds);
  }
  return results;
}

function groupAndFilterEntities(tokenPredictions, scoreThreshold = 0.01) {
  if (!tokenPredictions.length) return [];

  const wordGroups = [];
  let currentGroup = [];

  for (const token of tokenPredictions) {
    // Heuristic: new word if gap in character offsets
    const isNewWord =
      !currentGroup.length ||
      token.start > currentGroup[currentGroup.length - 1].end;

    if (isNewWord && currentGroup.length) {
      wordGroups.push(currentGroup);
      currentGroup = [token];
    } else {
      currentGroup.push(token);
    }
  }
  if (currentGroup.length) wordGroups.push(currentGroup);

  const spans = [];
  for (const group of wordGroups) {
    let maxScore = -1;
    let bestLabel = "O";
    for (const t of group) {
      if (t.predictedScore > maxScore) {
        maxScore = t.predictedScore;
        bestLabel = t.predictedLabel;
      }
    }
    if (bestLabel !== "O" && maxScore >= scoreThreshold) {
      const cleanLabel = bestLabel.includes("-")
        ? bestLabel.split("-").slice(1).join("-")
        : bestLabel;
      spans.push({
        label: cleanLabel,
        start: group[0].start,
        end: group[group.length - 1].end,
        activation: maxScore,
        value: "",
      });
    }
  }
  return spans;
}

// Public API
export async function analyze(
  texts,
  {
    scoreThreshold = 0.001,
    batchSize = 32,
    multilingual = false,
    classifyPii = false,
    developerVerbose = false,
  } = {}
) {
  const { model, tokenizer } = await getModelAndTokenizer({
    multilingual,
    classifyPii,
  });
  const id2label = {};
  for (const [k, v] of Object.entries(model.config.id2label || {})) {
    id2label[parseInt(k)] = v;
  }

  const hasBIO = Object.values(id2label).some((v) => v.startsWith("B-"));
  const results = [];

  for (const text of texts) {
    let spanDicts;

    if (hasBIO) {
      const { logits: rawLogits, offsets, numLabels } =
        await getSlidingWindowLogits(text, model, tokenizer);
      const logits = applyAntiOBias(rawLogits, id2label);
      const rawSpans = decodeBIO(logits, offsets, id2label);
      const spans = postprocess(rawSpans, text);

      spanDicts = spans
        .filter(([, , , score]) => score >= scoreThreshold)
        .map(([start, end, label, score]) => ({
          label,
          start,
          end,
          activation: score,
          value: text.slice(start, end),
        }));
    } else {
      const tokenPreds = (
        await getTokenPredictions([text], model, tokenizer)
      )[0];
      spanDicts = groupAndFilterEntities(tokenPreds, scoreThreshold);
      for (const span of spanDicts) {
        span.value = text.slice(span.start, span.end);
      }
    }

    const resultItem = { spans: spanDicts };
    if (developerVerbose) {
      resultItem.developerDetails = hasBIO
        ? {
            pipeline: "v2_production",
            steps: [
              "sliding_window", "anti_o_bias", "bi_fix",
              "i_continues", "left_expand", "short_trim",
              "label_merge", "right_trim", "dedup",
            ],
          }
        : (await getTokenPredictions([text], model, tokenizer))[0];
    }
    results.push(resultItem);
  }

  return results;
}

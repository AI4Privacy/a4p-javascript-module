import { analyze } from "./core/semanticLayer.js";

function maskText(text, spans) {
  if (!spans.length) return { masked: text, replacements: [] };

  const sorted = [...spans].sort((a, b) => a.start - b.start);
  let masked = "";
  const replacements = [];
  let lastEnd = 0;

  for (let i = 0; i < sorted.length; i++) {
    const span = sorted[i];
    let effectiveStart = span.start;
    while (effectiveStart < span.end && /\s/.test(text[effectiveStart])) {
      effectiveStart++;
    }
    if (effectiveStart >= span.end) {
      masked += text.slice(lastEnd, span.end);
      lastEnd = span.end;
      continue;
    }
    masked += text.slice(lastEnd, effectiveStart);
    const placeholder = `[PII_${i + 1}]`;
    masked += placeholder;
    replacements.push({
      label: span.label,
      start: effectiveStart,
      end: span.end,
      value: text.slice(effectiveStart, span.end),
      labelIndex: i + 1,
      activation: span.activation,
    });
    lastEnd = span.end;
  }
  masked += text.slice(lastEnd);
  return { masked, replacements };
}

export async function protect(
  text,
  {
    verbose = false,
    scoreThreshold = 0.01,
    multilingual = false,
    classifyPii = false,
    developerVerbose = false,
  } = {}
) {
  const [result] = await analyze([text], {
    scoreThreshold,
    batchSize: 1,
    multilingual,
    classifyPii,
    developerVerbose,
  });

  const { masked, replacements } = maskText(text, result.spans);

  if (!verbose && !developerVerbose) return masked;

  const out = { originalText: text, maskedText: masked, replacements };
  if (developerVerbose) out.developerDetails = result.developerDetails;
  return out;
}

export async function batchProtect(
  texts,
  {
    verbose = false,
    scoreThreshold = 0.01,
    batchSize = 32,
    multilingual = false,
    classifyPii = false,
    developerVerbose = false,
  } = {}
) {
  const results = await analyze(texts, {
    scoreThreshold,
    batchSize,
    multilingual,
    classifyPii,
    developerVerbose,
  });

  return texts.map((text, i) => {
    const { masked, replacements } = maskText(text, results[i].spans);
    if (!verbose && !developerVerbose) return masked;
    const out = { originalText: text, maskedText: masked, replacements };
    if (developerVerbose) out.developerDetails = results[i].developerDetails;
    return out;
  });
}

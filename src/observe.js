import { analyze } from "./core/semanticLayer.js";

export async function observe(
  texts,
  {
    scoreThreshold = 0.01,
    batchSize = 32,
    multilingual = false,
    classifyPii = false,
    developerVerbose = false,
  } = {}
) {
  const isSingle = typeof texts === "string";
  const textArray = isSingle ? [texts] : texts;

  const allResults = await analyze(textArray, {
    scoreThreshold,
    batchSize,
    multilingual,
    classifyPii,
    developerVerbose,
  });

  const labelCounts = {};
  let textsWithPii = 0;

  for (const result of allResults) {
    if (result.spans.length) textsWithPii++;
    for (const span of result.spans) {
      labelCounts[span.label] = (labelCounts[span.label] || 0) + 1;
    }
  }

  const totalEntities = Object.values(labelCounts).reduce((a, b) => a + b, 0);
  const privacyMasks = allResults.map((r) => r.spans);

  const out = {
    numTextsProcessed: textArray.length,
    numTextsWithPii: textsWithPii,
    piiEntityCounts: labelCounts,
    totalPiiEntitiesFound: totalEntities,
    privacyMask: isSingle ? privacyMasks[0] : privacyMasks,
  };

  if (developerVerbose) {
    const devDetails = allResults.map((r) => r.developerDetails || []);
    out.developerDetails = isSingle ? devDetails[0] : devDetails;
  }

  return out;
}

export function reidentify(maskedText, replacements) {
  if (!replacements || !replacements.length) return maskedText;

  let text = maskedText;
  const sorted = [...replacements].sort(
    (a, b) => (b.labelIndex || 0) - (a.labelIndex || 0)
  );

  for (const r of sorted) {
    const idx = r.labelIndex;
    const value = r.value || "";
    if (idx == null) continue;
    text = text.replaceAll(`[PII_${idx}]`, value);
  }
  return text;
}

export function batchReidentify(results) {
  return results.map((result) =>
    reidentify(result.maskedText || "", result.replacements || [])
  );
}

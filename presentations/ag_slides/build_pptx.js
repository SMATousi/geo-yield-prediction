// Builds ag_slides.pptx (same content as ag_slides.tex). Run: NODE_PATH=<dir with pptxgenjs> node build_pptx.js
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const THEME = {
  name: "Field", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F1A17", lt1: "FFFFFF", dk2: "63402B", lt2: "EEF3EA", accent1: "2E7D32", accent2: "63402B",
            accent3: "A5D6A7", accent4: "C62828", accent5: "1565C0", accent6: "8D8D8D", hlink: "1565C0", folHlink: "6A1B9A" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Yield-ReFiNe for an agricultural audience";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Title only",
  background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
    fontSize: 32, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "" } }],
  slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});

const bullets = (items, size = 16) => items.map((it, i) => ({
  text: it.map ? undefined : it, options: { bullet: { indent: 18 }, paraSpaceAfter: 10, fontSize: size, color: C.text1, breakLine: i < items.length - 1 },
}));
// rich bullet: array of [text, bold?] runs -> one paragraph
function richList(paras, size = 16) {
  const runs = [];
  paras.forEach((p, i) => p.forEach((r, j) => {
    const [t, em] = Array.isArray(r) ? r : [r, false];
    const o = { fontSize: size, color: em ? C.accent1 : C.text1, bold: !!em };
    if (j === 0) Object.assign(o, { bullet: { indent: 18 }, paraSpaceAfter: 10 });
    if (j === p.length - 1 && i < paras.length - 1) o.breakLine = true;
    runs.push({ text: t, options: o });
  }));
  return runs;
}

pres.addSection({ title: "Talk" });

// ---------------------------------------------------------------- 1
let s = pres.addSlide({ masterName: "Title only", sectionTitle: "Talk" });
s.addText("Yield maps from satellites: are they good where it matters?", { placeholder: "title" });
s.addText(richList([
  ["Variable-rate inputs, management zones and on-farm trials need to know ", ["where inside a field", 1], " yield is high or low."],
  ["Satellite yield models are usually scored over many fields at once (R² pooled across fields)."],
  ["That score mostly rewards getting the ", ["field averages", 1], " right: a map that is flat inside every field still scores ", ["0.48", 1], ", as good as the best published model."],
  ["Scoring only the pattern inside each field (", ["within-field R²", 1], "), the best published model explains only ", ["about 1/4", 1], " of the in-field yield variation."],
]), { x: 0.6, y: 1.45, w: 5.7, h: 5.2, valign: "top", margin: 0, isTextBox: true, objectName: "Problem bullets" });
s.addImage({ path: "figures/teaser.png", x: 6.65, y: 1.5, w: 6.1, h: 6.1 * 686 / 1016, altText: "Ground truth, a field-average map, MMGF and Yield-ReFiNe maps with pooled and within-field R2", objectName: "Teaser maps" });
s.addText("YieldSAT benchmark (CVPR 2026): 2,173 field seasons, 10 m yield maps, 4 countries.",
  { x: 6.65, y: 5.75, w: 6.1, h: 0.35, fontSize: 11, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "Teaser caption" });
s.addNotes("A map that is flat inside every field, at the true field mean, has no in-field skill but scores pooled R² 0.48 on YieldSAT, about the same as the best published model (MMGF). Within-field R² centers each field on its own mean, so it scores only the in-field pattern: MMGF 0.26, the flat map 0.00.");

// ---------------------------------------------------------------- 2
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Talk" });
s.addText("Yield-ReFiNe: a model built for the in-field pattern", { placeholder: "title" });
const ideas = [
  ["Field context", "Every 10 m spot “knows” which field it is in and where it sits in that field (edge, center, low spot…), not just its own pixel."],
  ["Compare neighbors", "Training penalizes getting the difference between nearby spots wrong (“this spot yields 1 t/ha more than that one”), which is what zone maps rely on."],
];
ideas.forEach(([h, t], i) => {
  const y = 1.5 + i * 2.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 6.0, h: 1.8, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: `Idea ${i + 1} card` });
  s.addShape(pres.shapes.OVAL, { x: 0.85, y: y + 0.3, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { type: "none" }, objectName: `Idea ${i + 1} badge` });
  s.addText(String(i + 1), { x: 0.85, y: y + 0.3, w: 0.6, h: 0.6, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `Idea ${i + 1} number` });
  s.addText([{ text: h, options: { fontSize: 18, bold: true, color: C.text2, breakLine: true } },
             { text: t, options: { fontSize: 15, color: C.text1 } }],
    { x: 1.7, y: y + 0.2, w: 4.7, h: 1.45, valign: "top", margin: 0, isTextBox: true, objectName: `Idea ${i + 1} text` });
});
s.addText([{ text: "Result: ", options: { bold: true, color: C.accent1 } }, { text: "best in-field accuracy in all three tests, while field averages also improve." }],
  { x: 0.6, y: 5.75, w: 6.0, h: 0.7, fontSize: 16, color: C.text1, margin: 0, isTextBox: true, objectName: "Result line" });

s.addText("Within-field R² (share of in-field yield variation explained)", { x: 7.2, y: 1.5, w: 5.5, h: 0.4, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Table heading" });
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent1 } } });
const row = (a, b, c) => [{ text: a }, { text: b }, { text: c, options: { bold: true, color: C.accent1 } }];
s.addTable([[hdr("Test"), hdr("Best published"), hdr("Yield-ReFiNe")],
  row("Random fields", "0.26", "0.29"), row("New year", "0.20", "0.22"), row("New region", "0.21", "0.24")],
  { x: 7.2, y: 2.0, w: 5.5, colW: [2.1, 1.7, 1.7], rowH: 0.45, fontSize: 15, fontFace: THEME.bodyFontFace, color: C.text1, align: "center", valign: "middle",
    border: { type: "solid", pt: 0.75, color: "D0D7CC" }, objectName: "Within-field R2 table" });
s.addText("YieldSAT, mean of nine country–crop pairs; best published = MMGF.", { x: 7.2, y: 4.1, w: 5.5, h: 0.3, fontSize: 11, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "Table caption" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.2, y: 4.65, w: 5.5, h: 1.8, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "Next lever card" });
s.addText([{ text: "The model already uses nearly all that 10 m imagery can tell about the in-field pattern, and accuracy drops as imagery gets coarser. ", options: { color: C.text1 } },
           { text: "Better imagery is the next lever.", options: { bold: true, color: C.accent1 } }],
  { x: 7.45, y: 4.8, w: 5.0, h: 1.5, fontSize: 15, valign: "middle", margin: 0, isTextBox: true, objectName: "Next lever text" });
s.addNotes("Tests: random fields = 10-fold cross-validation over fields (CV10); new year = leave one year out (LOYO); new region = leave one region out (LORO). The information analysis: Yield-ReFiNe extracts nearly all the transferable information in the 10 m inputs, and retraining on coarsened Sentinel-2 (20, 30, 60 m) lowers within-field R² while pooled R² stays flat.");

// ---------------------------------------------------------------- 3
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Talk" });
s.addText("Missouri on-farm trials: finer imagery sharpens the map", { placeholder: "title" });
const stats = [["84", "on-farm trial field seasons, corn and soybean, 2018–2025"], ["2,452 ha", "yield rebuilt from raw yield-monitor logs and cleaned"]];
stats.forEach(([n, l], i) => {
  const y = 1.45 + i * 1.25;
  s.addText(n, { x: 0.6, y, w: 2.3, h: 0.9, fontSize: 36, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle", margin: 0, isTextBox: true, objectName: `Stat ${i + 1} number` });
  s.addText(l, { x: 2.95, y, w: 2.85, h: 0.9, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `Stat ${i + 1} label` });
});
s.addText("Inputs: 3 m PlanetScope, 10 m Sentinel-2, 1 m elevation, soil, weather.", { x: 0.6, y: 3.95, w: 5.2, h: 0.5, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, objectName: "Inputs line" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.6, w: 5.2, h: 1.95, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "PlanetScope card" });
s.addText([
  { text: "Adding 3 m PlanetScope", options: { bold: true, color: C.text2, fontSize: 16, breakLine: true } },
  { text: "Within-field R²: 0.31 → ", options: { bullet: { indent: 16 } } }, { text: "0.36", options: { bold: true, color: C.accent1 } }, { text: " (random fields), 0.28 → " }, { text: "0.37", options: { bold: true, color: C.accent1 } }, { text: " (new year)", options: { breakLine: true } },
  { text: "Also helps on YieldSAT: 26 of 27 tests improve", options: { bullet: { indent: 16 } } },
], { x: 0.8, y: 4.7, w: 4.85, h: 1.75, fontSize: 14, color: C.text1, valign: "middle", margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: "PlanetScope text" });

const iw = 6.75, ih = iw * 1329 / 2244;
s.addImage({ path: "figures/yield_maps_own_best_soy.png", x: 6.15, y: 1.45, w: iw, h: ih, altText: "Two Missouri soybean fields: ground truth, prediction and their deviations from the field mean", objectName: "Soybean maps" });
s.addText("Two Missouri soybean fields, held-out test. Right: yield above (blue) or below (red) the field average.",
  { x: 6.15, y: 1.5 + ih, w: iw, h: 0.4, fontSize: 11, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "Maps caption" });
s.addText([{ text: "Take-home: ", options: { bold: true, color: C.accent1 } },
           { text: "judge yield maps by the pattern inside the field; field context, neighbor comparison and finer imagery all move that number." }],
  { x: 6.15, y: 6.05, w: iw, h: 0.6, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Take-home" });
s.addNotes("These are the two soybean fields the model predicts best (validation-selected model, 10-fold CV), so they are a best case; say so when presenting. Numbers: Yield-ReFiNe with Sentinel-2 only vs with PlanetScope 3x3 + 30 m window, mean over corn and soybean, three seeds.");

(async () => {
  await pres.writeFile({ fileName: "ag_slides.pptx" });
  await applyTheme("ag_slides.pptx", THEME);
  console.log("written");
})();

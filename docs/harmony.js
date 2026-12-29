/* The textbook rule, used only to mark the model's answers. Mirrors wuglens/harmony.py. */
(function (root) {
  "use strict";
  const FRONT = "eiöü", BACK = "aıou", ROUND = "oöuü", VOICELESS = "fstkçşhp";
  const isVowel = (c) => FRONT.includes(c) || BACK.includes(c);
  const SUFFIXES = [
    { key: "plural", tpl: "lAr", en: "plural", tr: "çoğul" },
    { key: "locative", tpl: "DA", en: "in / at", tr: "bulunma" },
    { key: "ablative", tpl: "DAn", en: "from", tr: "ayrılma" },
    { key: "accusative", tpl: "I", en: "the (object)", tr: "belirtme" },
    { key: "genitive", tpl: "In", en: "of", tr: "tamlayan" },
    { key: "our", tpl: "ImIz", en: "our", tr: "bizim" },
    { key: "with", tpl: "lI", en: "with", tr: "-li" },
  ];
  const lastVowel = (w) => [...w].reverse().find(isVowel);
  function attach(stem, tpl) {
    let w = stem;
    for (let c of tpl) {
      const v = lastVowel(w);
      if (c === "A") c = FRONT.includes(v) ? "e" : "a";
      else if (c === "I") c = FRONT.includes(v) ? (ROUND.includes(v) ? "ü" : "i") : (ROUND.includes(v) ? "u" : "ı");
      else if (c === "D") c = VOICELESS.includes(w[w.length - 1]) ? "t" : "d";
      w += c;
    }
    return w.slice(stem.length);
  }
  function forms(tpl) {
    const s = new Set();
    for (const v of "aeıioöuü") for (const e of "ms") s.add(attach("b" + v + e, tpl));
    return [...s];
  }
  const lower = (s) => s.replace(/İ/g, "i").replace(/I/g, "ı").toLowerCase();
  const api = { SUFFIXES, FRONT, BACK, isVowel, attach, forms, lower };
  root.Harmony = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);

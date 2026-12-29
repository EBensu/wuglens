(function () {
  "use strict";
  const $ = (id) => document.getElementById(id), H = window.Harmony, R = window.WUGLENS_RESULTS;
  const model = new window.WugLensEngine(window.WUGLENS_MODEL), writer = model.fork();
  const pen = document.createElement("canvas").getContext("2d");
  const NS = "http://www.w3.org/2000/svg";
  let tr = false, pick = 0, answers = [], stem = R.examples[0], timer = 0, writing = 0;

  R.models = Object.fromEntries(["base", "tiny", ...Object.keys(R.models)].map((k) => [k, R.models[k]]));

  const t = (en, trk) => (tr ? trk : en);
  const pct = (v, d = 0) => (tr ? "%" + (100 * v).toFixed(d).replace(".", ",") : (100 * v).toFixed(d) + "%");
  const num = (v, d) => { const s = v.toFixed(d); return tr ? s.replace(".", ",") : s; };
  const cls = (c) => (H.FRONT.includes(c) ? "f" : H.BACK.includes(c) ? "b" : "");
  function el(tag, attrs = {}, text) {
    const n = document.createElement(tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function sv(tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function coloured(parent, s) {
    for (const c of s) { const k = cls(c); parent.append(k ? el("span", { class: k }, c) : c); }
    return parent;
  }

  /* ---------- the word ---------- */
  const PREFIX = "\nbu ";
  const lastAt = (w) => { let k = -1; [...w].forEach((c, i) => { if (H.isVowel(c)) k = i; }); return k; };

  const pushed = () => {
    const from = PREFIX.length + stem.length - 1;
    return [{ ...R.push, amount: +$("push").value, from }, { ...R.round, amount: +$("round").value, from }];
  };

  function ask() {
    const at = lastAt(stem), hide = $("hide").checked ? PREFIX.length + at : -1;
    answers = H.SUFFIXES.map((s) => {
      const forms = H.forms(s.tpl), p = model.compare(PREFIX + stem, forms.map((f) => f + " "), hide, pushed());
      const opts = forms.map((f, i) => ({ f, p: p[i] })).sort((a, b) => b.p - a.p);
      return { ...s, opts, rule: H.attach(stem, s.tpl) };
    });
    const ok = answers.filter((a) => a.opts[0].f === a.rule).length;
    $("note").textContent = t(`${ok} of ${answers.length} suffixes follow the rule for "${stem}".`,
      `"${stem}" için ${answers.length} ekin ${ok} tanesi kurala uyuyor.`);
    $("pushsay").textContent = +$("push").value || +$("round").value
      ? t(`The word is the same. Only the hidden state after layer ${R.push.layer + 1} has moved.`, `Kelime aynı. Yalnızca ${R.push.layer + 1}. katmandan sonraki iç durum kaydı.`)
      : t("Untouched. Drag towards the vowels the word does not have.", "Dokunulmadı. Kelimede olmayan ünlü türüne doğru sürükle.");
    rows();
    arcs();
  }

  function rows() {
    const box = $("rows"), focus = box.contains(document.activeElement);
    box.replaceChildren(...answers.map((a, i) => {
      const b = el("button", { type: "button", role: "radio", "aria-checked": i === pick, tabindex: i === pick ? 0 : -1 });
      const top = a.opts[0], w = el("span", { class: "w" });
      w.append(stem);
      const suf = coloured(el("span"), top.f);
      if (top.f !== a.rule) { suf.className = "miss"; suf.title = t("The rule gives ", "Kurala göre: ") + stem + a.rule; }
      w.append(suf);
      const o = el("span", { class: "o" });
      a.opts.forEach((x, k) => {
        if (x.p < 0.004) return;
        const seg = el("i", { style: `width:${100 * x.p}%`, class: k ? "" : "top", title: `-${x.f} ${pct(x.p, 1)}` });
        if (x.p > 0.16) seg.textContent = "-" + x.f + (x.p > 0.45 ? " " + pct(x.p) : "");
        o.append(seg);
      });
      b.append(el("span", { class: "g" }, t(a.en, a.tr)), w, o);
      b.addEventListener("click", () => { pick = i; rows(); arcs(); box.children[i].focus(); });
      return b;
    }));
    if (focus) box.children[pick].focus();
  }
  $("rows").addEventListener("keydown", (e) => {
    const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    pick = (pick + d + answers.length) % answers.length;
    rows(); arcs(); $("rows").children[pick].focus();
  });

  /* Attention at the moment the suffix's first vowel is being chosen. */
  function arcs() {
    const a = answers[pick], suffix = a.opts[0].f, word = stem + suffix, svg = $("arcs");
    const target = stem.length + [...suffix].findIndex(H.isVowel);
    const at = lastAt(stem), hide = $("hide").checked ? PREFIX.length + at : -1;
    const ids = model.encode(PREFIX + word.slice(0, target)), [L, h] = R.head;
    let trace;
    ids.forEach((id, k) => { trace = []; model.step(id, k, hide, trace, pushed()); });
    const w = trace[L][h].slice(PREFIX.length);
    const W = svg.clientWidth || 500, HH = svg.clientHeight || 290;
    svg.setAttribute("viewBox", `0 0 ${W} ${HH}`);
    pen.font = "700 100px Gabarito, sans-serif";
    const wide = [...word].map((c) => pen.measureText(c).width / 100 + 0.035), total = wide.reduce((p, q) => p + q, 0);
    const size = Math.min(118, (W - 8) / total), xs = [];
    wide.reduce((x, v) => { xs.push(x + (v * size) / 2); return x + v * size; }, (W - total * size) / 2);
    const X = (i) => xs[i], base = HH - size * 0.36, top = base - size * 0.86;
    svg.replaceChildren();
    w.forEach((v, i) => {
      if (v < 0.02) return;
      const dx = X(target) - X(i), up = Math.max(8, top - Math.min(top - 10, 26 + dx * 0.42) * 1.25);
      const c = cls(word[i]);
      svg.append(sv("path", {
        d: `M${X(target)} ${top}C${X(target)} ${up},${X(i)} ${up},${X(i)} ${top}`, fill: "none",
        stroke: c === "f" ? "var(--hf)" : c === "b" ? "var(--hb)" : "#fff",
        "stroke-width": 1 + 13 * v, "stroke-linecap": "round", opacity: 0.35 + 0.65 * v,
      }));
    });
    [...word].forEach((ch, i) => {
      const c = cls(ch), hidden = hide >= 0 && i === at;
      svg.append(sv("text", {
        x: X(i), y: base, "font-size": size, fill: c === "f" ? "var(--hf)" : c === "b" ? "var(--hb)" : "#fff",
        opacity: hidden ? 0.22 : i >= stem.length ? 1 : 0.92,
      }, ch));
    });
    svg.append(sv("path", { d: `M${X(stem.length) - wide[stem.length] * size * 0.45} ${base + size * 0.27}H${X(word.length - 1) + wide[word.length - 1] * size * 0.45}`, stroke: "#fff", "stroke-width": 3 }));
    const share = at >= 0 ? w[at] : 0;
    $("arcsay").textContent = hide >= 0
      ? t(`"${stem[at]}" is hidden, so the model must guess the suffix from the other letters.`, `"${stem[at]}" gizli; model eki diğer harflere bakarak tahmin etmek zorunda.`)
      : t(`Choosing the "${word[target]}" in -${suffix}: one attention head puts ${pct(share)} of its weight on "${stem[at]}", the last vowel. Turquoise is front, red is back.`,
        `-${suffix} ekindeki "${word[target]}" seçilirken bir dikkat başlığı ağırlığının ${pct(share)} kadarını son ünlü "${stem[at]}" harfine veriyor. Turkuaz ince, kırmızı kalın ünlü.`);
  }

  function setWord(raw) {
    const s = [...H.lower(raw)].filter((c) => "abcçdefgğhıijklmnoöprsştuüvyz".includes(c)).join("").slice(0, 12);
    if (!s || lastAt(s) < 0) {
      $("note").textContent = t("Type at least one vowel: a, e, ı, i, o, ö, u or ü.", "En az bir ünlü yaz: a, e, ı, i, o, ö, u veya ü.");
      return;
    }
    stem = s;
    ask();
  }
  $("word").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => setWord($("word").value), 140); });
  $("ask").addEventListener("submit", (e) => { e.preventDefault(); setWord($("word").value); });
  $("another").addEventListener("click", () => {
    const rest = R.examples.filter((w) => w !== stem);
    $("word").value = rest[Math.floor(Math.random() * rest.length)];
    setWord($("word").value);
  });
  $("hide").addEventListener("change", ask);
  for (const id of ["push", "round"]) $(id).addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(ask, 60); });

  /* ---------- charts ---------- */
  function lines(box, o) {
    const W = box.clientWidth, HH = 320, m = { l: 46, r: o.right, t: 14, b: 48 };
    const X = (v) => m.l + (W - m.l - m.r) * o.sx(v), Y = (v) => m.t + (HH - m.t - m.b) * (1 - (v - o.y0) / (1 - o.y0));
    const svg = sv("svg", { viewBox: `0 0 ${W} ${HH}`, height: HH, role: "img", "aria-label": o.title });
    for (const g of o.grid) {
      svg.append(sv("path", { d: `M${m.l} ${Y(g)}H${W - m.r}`, stroke: "var(--line)" }));
      svg.append(sv("text", { x: m.l - 8, y: Y(g) + 5, "text-anchor": "end" }, pct(g)));
    }
    if (o.chance) {
      svg.append(sv("path", { d: `M${m.l} ${Y(o.chance)}H${W - m.r}`, stroke: "var(--soft)", "stroke-dasharray": "2 5" }));
      svg.append(sv("text", { x: m.l + 4, y: Y(o.chance) + 18 }, t("guessing", "rastgele seçim")));
    }
    for (const [v, s] of o.ticks) svg.append(sv("text", { x: X(v), y: HH - 26, "text-anchor": "middle" }, s));
    svg.append(sv("text", { x: (m.l + W - m.r) / 2, y: HH - 4, "text-anchor": "middle" }, o.xlab));
    for (const s of o.series) {
      svg.append(sv("path", { d: "M" + s.pts.map(([x, y]) => `${X(x)} ${Y(y)}`).join("L"), fill: "none", stroke: s.colour, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-dasharray": s.dash || "" }));
      if (o.dots) for (const [x, y] of s.pts) svg.append(sv("circle", { cx: X(x), cy: Y(y), r: 5, fill: s.colour, stroke: "var(--bg)", "stroke-width": 2 }));
    }
    /* End labels, pushed apart so that none overlap. */
    const labs = o.series.map((s) => ({ s, y: Y(s.pts[s.pts.length - 1][1]) - 4 })).sort((a, b) => a.y - b.y);
    labs.forEach((l, i) => { l.y = Math.max(l.y, i ? labs[i - 1].y + 40 : m.t + 8); });
    const over = labs[labs.length - 1].y - (HH - m.b - 18);
    if (over > 0) labs.forEach((l) => { l.y -= over; });
    for (const { s, y } of labs) {
      svg.append(sv("path", { d: `M${W - m.r + 8} ${y - 5}h12`, stroke: s.colour, "stroke-width": 4 }));
      s.name.forEach((n, i) => svg.append(sv("text", { x: W - m.r + 25, y: y + i * 16, class: "lab" }, n)));
    }
    const hair = sv("path", { stroke: "var(--soft)", opacity: 0 }), tip = el("div", { class: "tip" });
    svg.append(hair);
    const xs = o.series[0].pts.map((p) => p[0]);
    const move = (e) => {
      const px = e.clientX - box.getBoundingClientRect().left;
      const k = xs.reduce((b, v, i) => (Math.abs(X(v) - px) < Math.abs(X(xs[b]) - px) ? i : b), 0);
      hair.setAttribute("d", `M${X(xs[k])} ${m.t}V${HH - m.b}`); hair.setAttribute("opacity", 1);
      tip.replaceChildren(el("b", {}, o.at(xs[k])));
      for (const s of o.series) {
        const p = s.pts.find((q) => q[0] === xs[k]);
        if (p) tip.append(el("div", {}, `${s.name.join(" ")}: ${pct(p[1], 1)}`));
      }
      tip.style.opacity = 1;
      tip.style.left = Math.max(0, Math.min(W - tip.offsetWidth, X(xs[k]) + 12)) + "px";
      tip.style.top = "8px";
    };
    svg.addEventListener("pointermove", move);
    svg.addEventListener("pointerleave", () => { tip.style.opacity = 0; hair.setAttribute("opacity", 0); });
    box.replaceChildren(svg, tip);
  }

  const M = R.models, big = M.base, small = M.tiny, count = M["7-gram"], tier = M["vowel-tier"];
  function charts() {
    const gap = (m) => Object.entries(m.gap).map(([k, v]) => [+k, v.acc]);
    lines($("gap"), {
      title: t("Accuracy by distance between vowel and suffix", "Ünlü ile ek arası uzaklığa göre doğruluk"),
      y0: 0, grid: [0, 0.25, 0.5, 0.75, 1], chance: R.gap_chance, right: 112, dots: true,
      sx: (v) => 0.04 + 0.92 * (v - 1) / 3, ticks: [1, 2, 3, 4].map((v) => [v, String(v)]),
      xlab: t("consonants between the vowel and the suffix", "ünlü ile ek arasındaki sessiz harf sayısı"),
      at: (v) => t(`${v} consonant${v > 1 ? "s" : ""}`, `${v} sessiz harf`),
      series: [
        { name: [t("Large", "Büyük"), "model"], colour: "var(--blue)", pts: gap(big) },
        { name: [t("Small", "Küçük"), "model"], colour: "var(--front)", pts: gap(small) },
        { name: [t("Counting", "Sayma"), "(7-gram)"], colour: "var(--back)", pts: gap(count) },
      ],
    });
    const pts = R.curve.filter((r) => r.chars > 0), lo = Math.log(pts[0].chars), hi = Math.log(pts[pts.length - 1].chars);
    lines($("curve"), {
      title: t("Accuracy on invented words during training", "Eğitim sırasında uydurma kelimelerde doğruluk"),
      y0: 0, grid: [0, 0.25, 0.5, 0.75, 1], chance: R.chance, right: 112,
      sx: (v) => (Math.log(v) - lo) / (hi - lo),
      ticks: [[3e5, t("0.3M", "0,3 mn")], [1e6, t("1M", "1 mn")], [3e6, t("3M", "3 mn")], [1e7, t("10M", "10 mn")], [3e7, t("30M", "30 mn")]].filter(([v]) => Math.log(v) < hi),
      xlab: t("characters read (log scale)", "okunan harf sayısı (logaritmik)"),
      at: (v) => t(`${(v / 1e6).toFixed(1)}M characters`, `${num(v / 1e6, 1)} milyon harf`),
      series: [
        { name: [t("Vowels", "Ünlüler"), t("agree", "uyumlu")], colour: "var(--front)", pts: pts.map((r) => [r.chars, r.agreeing]) },
        { name: [t("Vowels", "Ünlüler"), t("clash", "çatışıyor")], colour: "var(--back)", pts: pts.map((r) => [r.chars, r.clashing]) },
      ],
    });
  }

  function dose() {
    lines($("dose"), {
      title: t("Suffixes flipped by push strength", "İtme gücüne göre ters dönen ekler"),
      y0: 0, grid: [0, 0.25, 0.5, 0.75, 1], right: 112, dots: true,
      sx: (v) => 0.03 + 0.94 * v / 2, ticks: [0, 0.5, 1, 1.5, 2].map((v) => [v, num(v, 1)]),
      xlab: t("strength of the push", "itme gücü"), at: (v) => t(`strength ${v}`, `güç ${num(v, 1)}`),
      series: [
        { name: [t("Found", "Bulunan"), t("direction", "yön")], colour: "var(--blue)", pts: R.dose.map((r) => [r[0], r[1]]) },
        { name: [t("Random", "Rastgele"), t("direction", "yön")], colour: "var(--back)", pts: R.dose.map((r) => [r[0], r[2]]) },
      ],
    });
  }
  function bars(id, list, note) {
    $(id).replaceChildren(...list.map((x) => {
      if (typeof x === "string") return el("h3", {}, x);
      const [n, v, c] = x, d = el("div", { class: c || "" }), u = el("span");
      u.append(el("u", { style: `width:${100 * v}%` }));
      d.append(el("span", {}, n), u, el("b", {}, pct(v)));
      return d;
    }), el("p", { class: "small" }, note));
  }

  function words2() {
    const at = (d) => R.dose.find((r) => r[0] === d), S = (m, k, w) => pct(m.softening[k][w].acc);
    $("pushtext").textContent = t(
      `Inside the model, one direction separates words that want front vowels from words that want back vowels. It was found on half of the invented words and tested on the other half. Pushing along it moves ${pct(at(2)[1])} of the suffixes to the other side, while a random push of the same size moves ${pct(at(2)[2])}. The slider at the top does this to your own word.`,
      `Modelin içinde, ince ünlü isteyen kelimeleri kalın isteyenlerden ayıran tek bir yön var. Bu yön uydurma kelimelerin yarısında bulundu, diğer yarısında sınandı. Bu yönde itince eklerin ${pct(at(2)[1])} kadarı karşı tarafa geçiyor; aynı büyüklükte rastgele bir itme ise ${pct(at(2)[2])} düzeyinde kalıyor. En üstteki sürgü bunu senin kelimene yapıyor.`);
    const sq = R.square, mean = (k) => "ıiuü".split("").reduce((p, v) => p + sq.reach[v][k] / 4, 0);
    $("squaretext").textContent = t(
      `Four-way suffixes also need the lips right: ı and i are unrounded, u and ü are rounded. That has its own direction, nearly at right angles to the first (cosine ${num(sq.cosine, 2)}). With both, the model can be sent to a chosen vowel whatever the word is. Among words that would not have taken that vowel, it gets there ${pct(mean("moved"))} of the time, against ${pct(mean("random"))} for random pushes.`,
      `Dört biçimli eklerde dudakların durumu da önemli: ı ve i düz, u ve ü yuvarlak. Bunun ayrı bir yönü var ve ilkine neredeyse dik (kosinüs ${num(sq.cosine, 2)}). İkisi birlikte, kelime ne olursa olsun modeli seçilen ünlüye götürebiliyor. O ünlüyü normalde almayacak kelimelerde bile ${pct(mean("moved"))} oranında başarıyor; rastgele itmede bu ${pct(mean("random"))}.`);
    bars("square", "ıiuü".split("").map((v) => [t(`Sent to "${v}"`, `"${v}" hedefi`), sq.reach[v].moved, H.FRONT.includes(v) ? "alt" : "hot"]),
      t("Suffixes that reach the target vowel, counting only words that do not take it by themselves.", "Hedef ünlüye ulaşan ekler. Yalnızca o ünlüyü kendiliğinden almayan kelimeler sayıldı."));
    const inv = R.invented.harmony;
    $("inventtext").textContent = t(
      `So far the invented words came from a generator written by hand. Here the model makes up its own, letter by letter. None of them occurs in its training text, not even as the start of a longer word. Of ${inv.count} such words with two or more vowels, ${pct(inv.invented)} keep all vowels front or all back. Real words do so ${pct(inv.real)} of the time, and the same words with their vowels shuffled ${pct(inv.shuffled)}.`,
      `Buraya kadarki uydurma kelimeler elle yazılmış bir üreticiden geldi. Burada ise kelimeleri harf harf modelin kendisi uyduruyor. Hiçbiri eğitim metninde geçmiyor, daha uzun bir kelimenin başında bile. En az iki ünlülü ${inv.count} uydurmanın ${pct(inv.invented)} kadarında ünlülerin hepsi ince ya da hepsi kalın. Gerçek kelimelerde bu oran ${pct(inv.real)}, aynı uydurmaların ünlüleri karıştırılınca ${pct(inv.shuffled)}.`);
    $("softtext").textContent = t(
      `Turkish also softens a final k, p or ç before a vowel: kitap, kitabı. Long words do it regularly; short ones often do not (kök, kökü). On invented long words the model softens ${S(big, "all-2", "vowel")} of the time, well short of a firm rule. But it has noticed length: with a one-syllable word in k it softens only ${S(big, "k-1", "vowel")}, where counting letters gives ${S(count, "k-1", "vowel")}.`,
      `Türkçede sondaki k, p, ç ünlüden önce yumuşar: kitap, kitabı. Uzun kelimelerde bu düzenli, kısa kelimelerde ise çoğu zaman olmaz (kök, kökü). Model uydurma uzun kelimelerde ${S(big, "all-2", "vowel")} oranında yumuşatıyor; sağlam bir kural için az. Ama uzunluğu fark etmiş: k ile biten tek heceli kelimede yalnızca ${S(big, "k-1", "vowel")} yumuşatıyor, harf sayan modelde bu ${S(count, "k-1", "vowel")}.`);
    const v = (m, k) => m.softening[k].vowel.acc;
    bars("soft", [
      t("Two syllables ending in k", "k ile biten iki heceli kelime"),
      [t("Large model", "Büyük model"), v(big, "k-2")], [t("Small model", "Küçük model"), v(small, "k-2"), "alt"], [t("7-gram", "7-gram"), v(count, "k-2"), "hot"],
      t("One syllable ending in k", "k ile biten tek heceli kelime"),
      [t("Large model", "Büyük model"), v(big, "k-1")], [t("Small model", "Küçük model"), v(small, "k-1"), "alt"], [t("7-gram", "7-gram"), v(count, "k-1"), "hot"],
    ], t("How often k becomes ğ before a vowel. Turkish mostly wants this in the first group and not in the second.", "k harfinin ünlüden önce ğ olma oranı. Türkçe bunu çoğunlukla ilk grupta ister, ikincide istemez."));
  }

  function words() {
    const g = (m, k) => pct(m.gap[k].acc);
    $("gaptext").textContent = t(
      `A model that only counts letter sequences also does well when the last vowel sits right beside the suffix. Put two consonants in between and it drops to ${g(count, 2)}, while the transformer stays at ${g(big, 2)}. Endings of three or four consonants are not natural Turkish; they are there to find where each model breaks. A counting model that is handed the last vowel gets all of these right, so the task is not hard once you know where to look. The transformer was not told; it found out. At four, the training runs disagree widely, so the gap between the two transformers there means little.`,
      `Yalnızca harf dizilerini sayan bir model de, son ünlü ekin hemen yanındaysa başarılı. Araya iki sessiz harf girince ${g(count, 2)} düzeyine düşüyor, transformer ise ${g(big, 2)} düzeyinde kalıyor. Üç ya da dört sessizle biten kelimeler doğal Türkçe değil; her modelin nerede tıkandığını görmek için eklendi. Son ünlü eline verilen bir sayma modeli bunların hepsini doğru yapıyor; yani nereye bakılacağını bilince iş zor değil. Transformer'a bu söylenmedi, kendisi buldu. Dört sessizde eğitimler birbirinden çok ayrılıyor; iki transformer arasındaki fark orada pek bir şey söylemiyor.`);
    $("curvetext").textContent = t(
      `Each point asks snapshots of the large model, averaged over three training runs, for the suffixes of ${big.nonce.all.stems} invented words. In half of them the two vowels clash, like "bekom", so copying the general sound of the word fails and only the last vowel helps. After about two million characters the model is already near its final level. Reading more improved its prediction of ordinary text, not the rule.`,
      `Her nokta, büyük modelin o andaki hâline (üç eğitimin ortalaması) ${big.nonce.all.stems} uydurma kelimenin eklerini soruyor. Yarısında iki ünlü çatışıyor ("bekom" gibi); kelimenin genel sesine uymak işe yaramıyor, yalnızca son ünlü doğru cevabı veriyor. Yaklaşık iki milyon harften sonra model son düzeyine yaklaşmış oluyor. Daha fazla okumak kuralı değil, sıradan metni tahmin etmeyi geliştirdi.`);
    $("cuttext").textContent = t(
      "Attention drawings can mislead, so this is tested by removal. One letter at a time is hidden from everything after it, and the same questions are asked again. The box in the first panel does this to your own word.",
      "Dikkat çizimleri yanıltabilir; bu yüzden harfi çıkararak sınadım. Her seferinde bir harf, kendinden sonraki her şeyden gizleniyor ve aynı sorular yeniden soruluyor. İlk bölümdeki kutu bunu senin kelimene yapıyor.");
    bars("cut", [
      [t("Nothing hidden", "Hiçbiri gizli değil"), big.nonce.all.acc],
      [t("First letter", "İlk harf"), R.cut.onset.all.acc],
      [t("First vowel", "İlk ünlü"), R.cut.first.all.acc],
      [t("Last vowel", "Son ünlü"), R.cut.last.all.acc, "hot"],
    ], t(`Share of suffixes that follow the rule. Guessing gives ${pct(R.chance)}.`, `Kurala uyan eklerin payı. Rastgele seçim ${pct(R.chance)} verir.`));
    words2();

    const names = { "vowel-tier": t("Counting, given the last vowel", "Son ünlü verilen sayma"), base: t("Large transformer", "Büyük transformer"), tiny: t("Small transformer", "Küçük transformer") };
    const head = [t("Model", "Model"), t("Bits per letter", "Harf başına bit"), t("Invented words", "Uydurma kelimeler"), t("2 consonants away", "2 sessiz uzakta"), t("Irregular words", "Kural dışı kelimeler")];
    const thead = el("thead"), hr = el("tr"), body = el("tbody");
    head.forEach((h) => hr.append(el("th", { scope: "col" }, h)));
    thead.append(hr);
    for (const k in M) {
      const m = M[k], r = el("tr"), irr = `${num(m.irregular, m.runs.length > 1 ? 1 : 0)} / ${m.irregular_total}`;
      r.append(el("th", { scope: "row" }, names[k] || t(k, k)));
      const c = m.nonce.all;
      [num(m.test_bpc, 2), `${pct(c.acc, 1)}`, pct(m.gap[2].acc, 1), irr].forEach((v, i) => r.append(el("td", i === 1 ? { title: `95%: ${pct(c.lo, 1)} – ${pct(c.hi, 1)}` } : {}, v)));
      body.append(r);
    }
    $("table").replaceChildren(thead, body);
    $("tablenote").textContent = t(
      "Lower bits per letter means better prediction of unseen sentences. Irregular words are real loanwords such as \"saat\", whose plural is \"saatler\" although the rule says \"saatlar\"; these have to be remembered, not derived. That is what the extra size buys: the small model knows the rule as well as the large one but almost none of the exceptions. Transformer rows are averages of three training runs.",
      "Harf başına bit düştükçe model, görmediği cümleleri daha iyi tahmin ediyor demektir. Kural dışı kelimeler \"saat\" gibi gerçek alıntılar: çoğulu \"saatler\", oysa kural \"saatlar\" der. Bunlar türetilemez, ezberlenir. Büyük boyutun kazandırdığı da bu: küçük model kuralı büyük kadar biliyor, istisnaların ise neredeyse hiçbirini bilmiyor. Transformer satırları üç eğitimin ortalaması.");
  }

  /* ---------- inventing words ---------- */
  const Engine = window.WugLensEngine, K = window.WUGLENS_KNOWN;
  const words8 = new Engine.Bloom(K.words), starts = new Engine.Bloom(K.starts), rude = new Set(K.rude);
  const LETTER = /[abcçdefgğhıijklmnoöprsştuüvyz]/, WANTED = 12;
  const isNew = (w) => w.length >= 4 && w.length <= 8 && lastAt(w) >= 0 && !starts.has(w)
    && ![1, 2, 3].some((k) => w.length - k >= 4 && words8.has(w.slice(0, -k)));
  function isRude(w) {
    for (let i = 0; i < w.length; i++) for (let j = i + 3; j <= w.length; j++) if (rude.has(Engine.fnv(w.slice(i, j)))) return true;
    return false;
  }
  function show(list) {
    $("invented").replaceChildren(...list.map((w) => {
      const b = coloured(el("button", { type: "button" }), w);
      b.addEventListener("click", () => {
        $("word").value = w;
        $("push").value = $("round").value = 0;
        $("hide").checked = false;
        setWord(w);
        document.querySelector(".hero").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth" });
        $("word").focus({ preventScroll: true });
      });
      return b;
    }));
  }
  function invent() {
    const job = ++writing, T = +$("temp").value, found = [], until = performance.now() + 30000;
    $("go").disabled = true;
    $("invented").replaceChildren();
    /* The opening is read once; every word then continues from the same cached position. */
    const start = writer.encode(job % 2 ? "\nbu " : "\nyeni bir ");
    let opening;
    start.forEach((id, k) => { opening = writer.step(id, k); });
    const tick = () => {
      if (job !== writing) return;
      const stop = performance.now() + 40;
      while (performance.now() < stop && found.length < WANTED) {
        /* One word: add letters until something else comes. */
        let lp = opening, pos = start.length, w = "";
        while (w.length < 9) {
          const p = Array.from(lp, (v) => Math.exp(v / T)), z = p.reduce((a, b) => a + b, 0);
          let u = Math.random() * z, k = 0;
          while ((u -= p[k]) > 0 && k < p.length - 1) k++;
          if (!LETTER.test(writer.vocab[k])) break;
          w += writer.vocab[k];
          if (w.length < 9) lp = writer.step(k, pos++);
        }
        if (isNew(w) && !isRude(w) && !found.includes(w)) { found.push(w); show(found); }
      }
      if (found.length < WANTED && performance.now() < until) setTimeout(tick, 0);
      else $("go").disabled = false;
    };
    tick();
  }
  $("gen").addEventListener("submit", (e) => { e.preventDefault(); invent(); });
  $("temp").addEventListener("input", () => { $("tempv").textContent = num(+$("temp").value, 1); });

  /* ---------- language ---------- */
  document.querySelectorAll("[data-tr]").forEach((n) => { n.dataset.en = n.textContent; });
  function language() {
    document.documentElement.lang = tr ? "tr" : "en";
    document.querySelectorAll("[data-tr]").forEach((n) => { n.textContent = tr ? n.dataset.tr : n.dataset.en; });
    $("lang").textContent = tr ? "English" : "Türkçe";
    $("lang").lang = tr ? "en" : "tr";
    $("tempv").textContent = num(+$("temp").value, 1);
    words(); charts(); dose(); ask();
  }
  $("lang").addEventListener("click", () => { tr = !tr; language(); });
  let width = 0;
  new ResizeObserver(() => { if (innerWidth !== width) { width = innerWidth; charts(); dose(); arcs(); } }).observe(document.body);

  $("word").value = stem;
  language();
  show(R.invented.words.slice(0, WANTED));
  document.fonts.load("700 100px Gabarito", "ağ").then(arcs);
})();

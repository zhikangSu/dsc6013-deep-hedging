/* ===========================================
   VISUALS, PART A: title, problem, idea, replication, fair fight
   Every module draws from DATA (slides/deck/data.json, inlined at build time).
   SVG uses CSS variables and bilingual <text lang> pairs, so skins and language
   switch without redrawing; canvases redraw through their redraw() hook.
   =========================================== */
const TXT = (parent, x, y, zh, en, attrs = {}) => {
    const a = svgEl('text', Object.assign({ x, y, lang: 'zh' }, attrs), parent, zh);
    const b = svgEl('text', Object.assign({ x, y, lang: 'en' }, attrs), parent, en === undefined ? zh : en);
    return [a, b];
};
const pathD = pts => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join(' ');
const pct = (a, b) => 100 * (a - b) / b;

/* ---------- 00 title: the simulator's price paths fan out behind the title ---------- */
VIZ['s-title'] = {
    init(slide) { this.host = $('#title-fan', slide); this.anim = new Anim(); this.cv = makeCanvas(this.host); this.t = 1; },
    draw(t) {
        const { g, w, h } = this.cv, fan = DATA.paths.fan; this.t = t;
        g.clearRect(0, 0, w, h);
        const X = k => 60 + k / 30 * (w - 40), Y = s => 400 - (s - 100) * 21;
        g.lineWidth = 1.4;
        fan.forEach((p, i) => {
            const special = i < 3, n = Math.max(1, Math.floor(clamp(t * 1.25 - i * 0.004, 0, 1) * 30));
            g.strokeStyle = special ? [css('--rule'), css('--net'), css('--loss')][i] : css('--ref');
            g.globalAlpha = special ? 0.95 : 0.22; g.lineWidth = special ? 2.6 : 1.3;
            g.beginPath(); g.moveTo(X(0), Y(p[0]));
            for (let k = 1; k <= n; k++) g.lineTo(X(k), Y(p[k]));
            g.stroke();
        });
        g.globalAlpha = 0.5; g.strokeStyle = css('--muted'); g.setLineDash([6, 8]); g.lineWidth = 1.2;
        g.beginPath(); g.moveTo(0, Y(100)); g.lineTo(w, Y(100)); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
    },
    enter() { this.anim.stop(); this.anim.tween(4200, t => this.draw(t), null, easeOut); },
    leave() { this.anim.stop(); },
    redraw() { this.draw(this.t); },
};

/* ---------- 01 problem: one path, two sellers; then 500,000 paths ---------- */
VIZ['s-problem'] = {
    init(slide) {
        this.slide = slide; this.anim = new Anim();
        const host = $('#prob-path', slide), { s, w, h } = makeSvg(host); this.svg = s;
        const P = { x0: 86, x1: w - 20, y0: 24, y1: 380 }, Q = { y0: 492, y1: 612 };
        const demos = DATA.paths.demo;
        const lo = Math.min(...demos.flatMap(d => d.S)) - 1.5, hi = Math.max(...demos.flatMap(d => d.S)) + 1.5;
        const X = scaleLin(0, 30, P.x0, P.x1), Y = scaleLin(lo, hi, P.y1, P.y0), YP = scaleLin(0, 1, Q.y1, Q.y0);
        this.X = X; this.Y = Y;
        /* --- path view --- */
        const gp = this.gPath = svgEl('g', {}, s);
        for (let v = Math.ceil(lo / 5) * 5; v <= hi; v += 5) {
            svgEl('line', { x1: P.x0, x2: P.x1, y1: Y(v), y2: Y(v), style: 'stroke:var(--line)' }, gp);
            svgEl('text', { x: P.x0 - 14, y: Y(v) + 7, 'text-anchor': 'end' }, gp, v);
        }
        svgEl('line', { x1: P.x0, x2: P.x1, y1: Y(100), y2: Y(100), style: 'stroke:var(--muted);stroke-dasharray:8 8;stroke-width:1.6' }, gp);
        TXT(gp, P.x1 - 6, Y(100) - 12, '约定价 100', 'strike 100', { 'text-anchor': 'end' });
        TXT(gp, P.x0, P.y1 + 34, '第 0 天', 'day 0'); TXT(gp, P.x1, P.y1 + 34, '第 30 天（到期）', 'day 30 (expiry)', { 'text-anchor': 'end' });
        this.lines = demos.map(d => svgEl('path', { d: pathD(d.S.map((v, k) => [X(k), Y(v)])), fill: 'none', style: 'stroke:var(--ink);stroke-width:3.2;stroke-linejoin:round', pathLength: 1, 'stroke-dasharray': 1, 'stroke-dashoffset': 1 }, gp));
        this.ends = demos.map(d => { const g2 = svgEl('g', { opacity: 0 }, gp); svgEl('circle', { cx: X(30), cy: Y(d.S[30]), r: 8, style: 'fill:var(--ink)' }, g2); svgEl('text', { x: X(30) - 14, y: Y(d.S[30]) + (d.Z > 0 ? -16 : 34), 'text-anchor': 'end', class: 'big' }, g2, d.S[30].toFixed(1)); return g2; });
        // payout bracket for the first path
        const d0 = demos[0];
        this.pay = svgEl('g', { opacity: 0 }, gp);
        svgEl('line', { x1: X(30) + 12, x2: X(30) + 12, y1: Y(100), y2: Y(d0.S[30]), style: 'stroke:var(--loss);stroke-width:5' }, this.pay);
        /* position strip */
        this.gPos = svgEl('g', { opacity: 0 }, gp);
        svgEl('line', { x1: P.x0, x2: P.x1, y1: Q.y1, y2: Q.y1, style: 'stroke:var(--line)' }, this.gPos);
        svgEl('text', { x: P.x0 - 14, y: Q.y1 + 7, 'text-anchor': 'end' }, this.gPos, '0'); svgEl('text', { x: P.x0 - 14, y: Q.y0 + 7, 'text-anchor': 'end' }, this.gPos, '1');
        TXT(this.gPos, P.x0, Q.y0 - 22, '卖方乙的持股数量', 'Seller B’s shares held', { class: 'lbl', style: 'fill:var(--rule)' });
        this.clip = svgEl('clipPath', { id: 'prob-clip' }, s); this.clipRect = svgEl('rect', { x: P.x0, y: Q.y0 - 10, width: 0, height: Q.y1 - Q.y0 + 20 }, this.clip);
        this.posArea = demos.map(d => {
            const pts = []; d.bs_delta.pos.forEach((p, k) => { pts.push([X(k), YP(p)]); pts.push([X(k + 1), YP(p)]); });
            return svgEl('path', { d: pathD(pts) + ` L${X(30)} ${Q.y1} L${X(0)} ${Q.y1} Z`, 'clip-path': 'url(#prob-clip)', style: 'fill:color-mix(in srgb, var(--rule) 30%, transparent);stroke:var(--rule);stroke-width:2', opacity: 0 }, this.gPos);
        });
        /* --- histogram view: two stacked panels sharing one axis --- */
        const gh = this.gHist = svgEl('g', { opacity: 0 }, s);
        const H = DATA.heston.loss_hist, hx0 = 86, hx1 = w - 20, xmin = -1, xmax = 16, HX = scaleLin(xmin, xmax, hx0, hx1);
        this.cvar = { a: DATA.heston.rows.no_hedge.cvar95[0], b: DATA.heston.rows.bs_delta.cvar95[0] };
        const panel = (hd, colour, yTop, yBase, zh, en, cv, clipSpike) => {
            const sorted = hd.p.slice().sort((u, v) => v - u), ymax = (clipSpike ? sorted[1] : sorted[0]) * 1.18, Yv = v => yBase - Math.min(v, ymax) / ymax * (yBase - yTop);
            const pts = [], tail = []; let acc = 0, cut = hd.p.length;
            for (let i = hd.p.length - 1; i >= 0; i--) { acc += hd.p[i]; if (acc >= 0.05) { cut = i; break; } }
            hd.p.forEach((v, i) => { const xa = hd.x0 + i * hd.dx; if (xa < xmin || xa >= xmax) return; pts.push([HX(xa), Yv(v)], [HX(xa + hd.dx), Yv(v)]); if (i >= cut) tail.push([HX(xa), Yv(v)], [HX(xa + hd.dx), Yv(v)]); });
            svgEl('line', { x1: hx0, x2: hx1, y1: yBase, y2: yBase, style: 'stroke:var(--muted)' }, gh);
            svgEl('path', { d: pathD(pts) + ` L${pts[pts.length - 1][0]} ${yBase} L${pts[0][0]} ${yBase} Z`, style: `fill:color-mix(in srgb, var(${colour}) 24%, transparent);stroke:var(${colour});stroke-width:2.4` }, gh);
            TXT(gh, hx1, yTop + 6, zh, en, { 'text-anchor': 'end', class: 'lbl', style: `fill:var(${colour})` });
            const g2 = svgEl('g', { style: 'opacity:0;transition:opacity .8s' }, gh);
            svgEl('path', { d: pathD(tail) + ` L${tail[tail.length - 1][0]} ${yBase} L${tail[0][0]} ${yBase} Z`, style: 'fill:var(--loss);opacity:.8' }, g2);
            svgEl('line', { x1: HX(cv), x2: HX(cv), y1: yTop + 40, y2: yBase, style: 'stroke:var(--loss);stroke-width:2.5;stroke-dasharray:7 6' }, g2);
            TXT(g2, HX(cv) + 12, yTop + 62, `CVaR 95%：${cv.toFixed(2)}`, `CVaR 95%: ${cv.toFixed(2)}`, { class: 'lbl', style: 'fill:var(--loss)' });
            if (clipSpike) TXT(gh, HX(0) + 22, yTop + 34, `↑ ${Math.round(sorted[0] * 100)}% 的路径无赔付`, `↑ ${Math.round(sorted[0] * 100)}% of paths pay nothing`, { style: `fill:var(${colour})` });
            return g2;
        };
        this.tails = [panel(H.no_hedge, '--ref', 16, 250, '卖方甲 · 不对冲', 'Seller A · no hedge', this.cvar.a, true), panel(H.bs_delta, '--rule', 300, 534, '卖方乙 · 按 delta 对冲', 'Seller B · delta hedge', this.cvar.b, false)];
        for (let v = 0; v <= 15; v += 3) { svgEl('text', { x: HX(v), y: 566, 'text-anchor': 'middle' }, gh, v); svgEl('line', { x1: HX(v), x2: HX(v), y1: 534, y2: 542, style: 'stroke:var(--muted)' }, gh); }
        TXT(gh, (hx0 + hx1) / 2, 610, '到期净支出（向右为损失更大）· 50 万条模拟路径', 'net outlay at expiry (right = larger loss) · 500,000 simulated paths', { 'text-anchor': 'middle', class: 'lbl', style: 'fill:var(--muted)' });
    },
    caps(k) {
        const set = (id, zh, en) => { const el = $('#' + id, this.slide); el.innerHTML = `<span lang="zh">${zh}</span><span lang="en">${en}</span>`; };
        if (k >= 4) { set('prob-a-cap', 'CVaR 95%', 'CVaR 95%'); set('prob-b-cap', 'CVaR 95%', 'CVaR 95%'); }
        else { set('prob-a-cap', '到期赔付', 'payout at expiry'); set('prob-b-cap', '赔付减去股票盈利', 'payout minus stock gains'); }
        $('#prob-g-wrap', this.slide).style.opacity = k >= 4 ? 0 : 1;
    },
    set(id, v, d = 2, prefix = '') { const el = $('#' + id, this.slide), from = parseFloat(el.dataset.v || '0'); el.dataset.v = v; countTo(this.anim, el, from, v, 900, d, prefix); },
    draw(line, ms, cb) { this.anim.tween(ms, t => line.setAttribute('stroke-dashoffset', 1 - t), cb, easeInOut); },
    step(k, prev) {
        const d = DATA.paths.demo, fwd = k > prev, A = this.anim; A.stop();
        const show = (el, o) => { el.style.transition = 'opacity .6s'; el.setAttribute('opacity', o); el.style.opacity = o; };
        show(this.gPath, k <= 3 ? 1 : 0); show(this.gHist, k >= 4 ? 1 : 0);
        const cur = k >= 3 ? 1 : 0;
        this.lines.forEach((l, i) => { l.style.opacity = k === 0 ? 0 : (i === cur ? 1 : (i < cur ? 0.22 : 0)); if (k === 0) l.setAttribute('stroke-dashoffset', 1); });
        this.ends.forEach((e, i) => show(e, k >= 1 && i === cur ? 1 : 0)); show(this.pay, k >= 1 && k < 3 ? 1 : 0);
        show(this.gPos, k >= 2 ? 1 : 0); this.posArea.forEach((p, i) => p.setAttribute('opacity', i === cur ? 1 : 0));
        const full = this.X(30) - this.X(0);
        if (k === 1) { if (fwd) { this.lines[0].setAttribute('stroke-dashoffset', 1); this.draw(this.lines[0], 1700); } else this.lines[0].setAttribute('stroke-dashoffset', 0); this.set('prob-a', d[0].Z); }
        if (k === 2) { this.lines[0].setAttribute('stroke-dashoffset', 0); if (fwd) A.tween(1500, t => this.clipRect.setAttribute('width', full * t)); else this.clipRect.setAttribute('width', full); this.set('prob-a', d[0].Z); this.set('prob-g', d[0].bs_delta.gain[29]); this.set('prob-b', d[0].Z - d[0].bs_delta.gain[29]); }
        if (k === 3) { this.lines[0].setAttribute('stroke-dashoffset', 0); if (fwd) { this.lines[1].setAttribute('stroke-dashoffset', 1); this.clipRect.setAttribute('width', 0); this.draw(this.lines[1], 1500); A.tween(1500, t => this.clipRect.setAttribute('width', full * t)); } else { this.lines[1].setAttribute('stroke-dashoffset', 0); this.clipRect.setAttribute('width', full); } this.set('prob-a', d[1].Z); this.set('prob-g', d[1].bs_delta.gain[29]); this.set('prob-b', d[1].Z - d[1].bs_delta.gain[29]); }
        this.caps(k);
        if (k >= 4) { this.set('prob-a', this.cvar.a); this.set('prob-b', this.cvar.b); A.later(fwd ? 900 : 0, () => this.tails.forEach(t => { t.style.opacity = 1; })); }
        else this.tails.forEach(t => { t.style.opacity = 0; });
        if (k === 0) { ['prob-a', 'prob-b', 'prob-g'].forEach(id => { const el = $('#' + id, this.slide); el.dataset.v = 0; el.textContent = '0.00'; }); }
    },
    leave() { this.anim.stop(); },
};

/* ---------- 02 idea: simulator -> chain of small networks -> P&L -> risk -> gradient ---------- */
VIZ['s-idea'] = {
    init(slide) {
        this.anim = new Anim();
        const host = $('#idea-flow', slide), { s, w, h } = makeSvg(host); this.svg = s;
        const defs = svgEl('defs', {}, s);
        const mk = (id, v) => { const m = svgEl('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, orient: 'auto-start-reverse' }, defs); svgEl('path', { d: 'M0 0L10 5L0 10z', style: `fill:var(${v})` }, m); };
        mk('ah-m', '--muted'); mk('ah-l', '--loss');
        /* simulator */
        const sim = svgEl('g', {}, s);
        svgEl('rect', { x: 0, y: 130, width: 250, height: 250, rx: 14, style: 'fill:color-mix(in srgb, var(--panel) 80%, transparent);stroke:var(--line)' }, sim);
        TXT(sim, 125, 108, '模拟器', 'Simulator', { 'text-anchor': 'middle', class: 'lbl' });
        TXT(sim, 125, 416, '随机生成股价路径', 'random price paths', { 'text-anchor': 'middle' });
        this.simPaths = DATA.paths.fan.slice(6, 13).map(p => svgEl('path', { d: pathD(p.map((v, k) => [18 + k * 7.1, 255 - (v - 100) * 7.5])), fill: 'none', style: 'stroke:var(--ref);stroke-width:2;opacity:.75', pathLength: 1, 'stroke-dasharray': 1, 'stroke-dashoffset': 1 }, sim));
        svgEl('line', { x1: 262, x2: 316, y1: 255, y2: 255, style: 'stroke:var(--muted);stroke-width:2.5', 'marker-end': 'url(#ah-m)' }, s);
        /* chain of 30 per-day networks */
        const chain = svgEl('g', {}, s), x0 = 340, dx = 30.5, pos = DATA.paths.demo[0].deep_prev_true_s0.pos;
        TXT(chain, x0 + 15 * dx, 108, '30 个子网络，每个交易日一个', '30 sub-networks, one per trading day', { 'text-anchor': 'middle', class: 'lbl' });
        svgEl('line', { x1: x0, x2: x0 + 30 * dx - 12, y1: 150, y2: 150, style: 'stroke:var(--line);stroke-width:2' }, chain);
        TXT(chain, x0, 140, '当天的状态：价格、方差', 'today’s state: price, variance');
        this.nodes = []; this.bars = [];
        for (let k = 0; k < 30; k++) {
            const x = x0 + k * dx;
            svgEl('line', { x1: x + 9, x2: x + 9, y1: 150, y2: 186, style: 'stroke:var(--line);stroke-width:1.5' }, chain);
            this.nodes.push(svgEl('rect', { x, y: 188, width: 18, height: 56, rx: 5, style: 'fill:var(--panel);stroke:var(--net);stroke-width:1.6;transition:fill .35s' }, chain));
            if (k < 29) svgEl('line', { x1: x + 19, x2: x + dx - 1, y1: 216, y2: 216, style: 'stroke:var(--net);stroke-width:1.6;opacity:.7' }, chain);
            const hgt = clamp(pos[k], 0, 1) * 110;
            this.bars.push(svgEl('rect', { x: x + 1, y: 380 - hgt, width: 16, height: hgt, rx: 3, style: 'fill:var(--net);transform-box:fill-box;transform-origin:bottom;transform:scaleY(0);transition:transform .5s cubic-bezier(.16,1,.3,1)' }, chain));
        }
        svgEl('line', { x1: x0, x2: x0 + 30 * dx - 12, y1: 381, y2: 381, style: 'stroke:var(--line)' }, chain);
        TXT(chain, x0, 416, '第 1 天', 'day 1'); TXT(chain, x0 + 30 * dx - 12, 416, '第 30 天', 'day 30', { 'text-anchor': 'end' });
        TXT(chain, x0 + 15 * dx, 416, '输出：每天的持股数量', 'output: shares held each day', { 'text-anchor': 'middle', style: 'fill:var(--net)' });
        TXT(chain, x0 + 15 * dx, 272, '← 上期持仓作为下一期的输入 →', '← previous position is the next input →', { 'text-anchor': 'middle', style: 'fill:var(--net);opacity:.8' });
        svgEl('line', { x1: x0 + 30 * dx, x2: x0 + 30 * dx + 54, y1: 255, y2: 255, style: 'stroke:var(--muted);stroke-width:2.5', 'marker-end': 'url(#ah-m)' }, s);
        /* terminal P&L histogram with the tail marked */
        const hg = this.hist = svgEl('g', { opacity: 0, style: 'transition:opacity .8s' }, s), hx = 1330, hw = w - hx, H = DATA.heston.loss_hist.deep_prev_true_s0;
        TXT(hg, hx + hw / 2, 108, '到期盈亏的分布', 'P&L distribution at expiry', { 'text-anchor': 'middle', class: 'lbl' });
        const keep = H.p.map((v, i) => [H.x0 + i * H.dx, v]).filter(a => a[0] >= -2.4 && a[0] < 9.6), bw = hw / keep.length, mx = Math.max(...keep.map(a => a[1]));
        let acc = 0, cutX = 1e9; for (let i = H.p.length - 1; i >= 0; i--) { acc += H.p[i]; if (acc >= 0.05) { cutX = H.x0 + i * H.dx; break; } }
        keep.forEach((a, i) => svgEl('rect', { x: hx + i * bw, y: 380 - a[1] / mx * 230, width: Math.max(1, bw - 1.5), height: a[1] / mx * 230, style: `fill:var(${a[0] >= cutX ? '--loss' : '--net'});opacity:${a[0] >= cutX ? 0.95 : 0.55}` }, hg));
        svgEl('line', { x1: hx, x2: w, y1: 381, y2: 381, style: 'stroke:var(--line)' }, hg);
        TXT(hg, w, 416, '目标只计入最坏的这一段', 'only this worst part counts', { 'text-anchor': 'end', style: 'fill:var(--loss)' });
        /* gradient flowing back */
        const gg = this.grad = svgEl('g', { opacity: 0, style: 'transition:opacity .8s' }, s);
        this.gradPath = svgEl('path', { d: `M ${w - 150} 440 C ${w - 150} 520, ${x0 + 30 * dx} 500, ${x0 + 15 * dx} 500 L ${x0 + 40} 500 C ${x0 + 10} 500, ${x0 + 9} 480, ${x0 + 9} 452`, fill: 'none', style: 'stroke:var(--loss);stroke-width:3;stroke-dasharray:10 9', 'marker-end': 'url(#ah-l)' }, gg);
        TXT(gg, x0 + 15 * dx, 536, '反向传播：更新各子网络的参数，降低尾部损失', 'backpropagation: update every sub-network to reduce the tail loss', { 'text-anchor': 'middle', class: 'lbl', style: 'fill:var(--loss)' });
    },
    step(k, prev) {
        const A = this.anim; A.stop(); const fwd = k > prev;
        this.simPaths.forEach((p, i) => { if (k >= 1 && fwd && prev < 1) A.tween(900 + i * 130, t => p.setAttribute('stroke-dashoffset', 1 - t)); else p.setAttribute('stroke-dashoffset', k >= 1 ? 0 : 1); });
        this.nodes.forEach((n, i) => { const on = k >= 1; n.style.transitionDelay = (on && fwd && prev < 1 ? 500 + i * 45 : 0) + 'ms'; n.style.fill = on ? 'color-mix(in srgb, var(--net) 55%, var(--panel))' : 'var(--panel)'; });
        this.bars.forEach((b, i) => { const on = k >= 1; b.style.transitionDelay = (on && fwd && prev < 1 ? 620 + i * 45 : 0) + 'ms'; b.style.transform = on ? 'scaleY(1)' : 'scaleY(0)'; });
        this.hist.style.opacity = k >= 2 ? 1 : 0; this.hist.setAttribute('opacity', k >= 2 ? 1 : 0);
        this.grad.style.opacity = k >= 3 ? 1 : 0; this.grad.setAttribute('opacity', k >= 3 ? 1 : 0);
        if (k >= 3) A.loop(t => this.gradPath.setAttribute('stroke-dashoffset', (-t * 60) % 19));
    },
    leave() { this.anim.stop(); },
};

/* ---------- 03 watch it learn: histogram and day-15 position converge to the model hedge ---------- */
VIZ['s-learn'] = {
    init(slide) {
        this.slide = slide; this.anim = new Anim(); this.M = DATA.movie; this.f = 0;
        this.ch = makeCanvas($('#learn-hist', slide)); this.cd = makeCanvas($('#learn-delta', slide));
        if (!this.M) return;
        // overlay labels (SVG, bilingual)
        const o1 = makeSvg($('#learn-hist', slide)).s, o2 = makeSvg($('#learn-delta', slide)).s;
        TXT(o1, 455, 550, '对冲误差：按理论价格收费后的到期盈亏', 'hedging error at expiry, after charging the theoretical price', { 'text-anchor': 'middle' });
        TXT(o1, 60, 30, '路径数', 'paths'); TXT(o2, 440, 550, '第 15 天的股价', 'stock price on day 15', { 'text-anchor': 'middle' });
        TXT(o2, 12, 30, '持股数量', 'shares held');
        const lg = (o, x, y, zh, en, v, dash) => { svgEl('line', { x1: x, x2: x + 44, y1: y - 7, y2: y - 7, style: `stroke:var(${v});stroke-width:4;${dash ? 'stroke-dasharray:3 0' : ''}` }, o); TXT(o, x + 54, y, zh, en, { class: 'lbl' }); };
        lg(o1, 560, 70, '模型对冲', 'model hedge', '--rule'); lg(o1, 560, 106, '网络', 'network', '--net');
        lg(o2, 100, 80, '模型对冲', 'model hedge', '--rule'); lg(o2, 100, 116, '网络', 'network', '--net');
        $('#learn-model', slide).textContent = fmt(this.M.model.price, 2);
        // rebin 0.05-wide bins to 0.1 and keep [-2, 2]
        const edges = this.M.hist_edges; this.rebin = h => { const out = []; for (let i = 0; i + 1 < h.length; i += 2) { const x = edges[i]; if (x >= -2.0001 && x < 1.9999) out.push(h[i] + h[i + 1]); } return out; };
        this.frames = this.M.frames.map(fr => ({ step: fr.step, price: fr.price, h: this.rebin(fr.hist), d: fr.delta_stock }));
        this.model = { h: this.rebin(this.M.model.hist), d: this.M.model.delta_stock };
        this.ymax = Math.max(...this.model.h) * 1.12;
    },
    at(f) {            // interpolated frame
        const F = this.frames, i = clamp(Math.floor(f), 0, F.length - 2), t = clamp(f - i, 0, 1), a = F[i], b = F[i + 1];
        const mix = (u, v) => u.map((x, j) => (x === null || v[j] === null ? (t < 0.5 ? x : v[j]) : lerp(x, v[j], t)));
        return { step: Math.round(lerp(a.step, b.step, t)), price: lerp(a.price, b.price, t), h: mix(a.h, b.h), d: mix(a.d, b.d) };
    },
    draw(f) {
        if (!this.M) return; this.f = f; const fr = this.at(f);
        const { g, w, h } = this.ch, x0 = 60, x1 = w - 16, y0 = 44, y1 = 470, n = fr.h.length, bw = (x1 - x0) / n;
        g.clearRect(0, 0, w, h); g.font = '21px ' + css('--font-mono'); g.fillStyle = css('--muted'); g.textAlign = 'center';
        g.strokeStyle = css('--line'); g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y1 + 0.5); g.lineTo(x1, y1 + 0.5); g.stroke();
        [-2, -1, 0, 1, 2].forEach(v => { const x = x0 + (v + 2) / 4 * (x1 - x0); g.fillText(v === 0 ? '0' : (v > 0 ? '+' + v : '−' + Math.abs(v)), x, y1 + 30); });
        g.setLineDash([5, 7]); g.beginPath(); const xz = x0 + 0.5 * (x1 - x0); g.moveTo(xz, y0); g.lineTo(xz, y1); g.stroke(); g.setLineDash([]);
        const Y = v => y1 - Math.min(v, this.ymax) / this.ymax * (y1 - y0);
        g.fillStyle = css('--net'); g.globalAlpha = 0.6;
        fr.h.forEach((v, i) => { const y = Y(v); g.fillRect(x0 + i * bw + 1, y, bw - 2, y1 - y); });
        g.globalAlpha = 1; g.strokeStyle = css('--rule'); g.lineWidth = 3.2; g.beginPath();
        this.model.h.forEach((v, i) => { const y = Y(v); if (i === 0) g.moveTo(x0, y); g.lineTo(x0 + i * bw, y); g.lineTo(x0 + (i + 1) * bw, y); });
        g.stroke();
        // day-15 position against spot
        const c = this.cd, G = c.g, sc = this.M.s_centres, X = scaleLin(sc[0], sc[sc.length - 1], 70, c.w - 20), YD = scaleLin(-0.15, 1.15, 470, 44);
        G.clearRect(0, 0, c.w, c.h); G.font = '21px ' + css('--font-mono'); G.fillStyle = css('--muted'); G.textAlign = 'right'; G.strokeStyle = css('--line'); G.lineWidth = 1;
        [0, 0.5, 1].forEach(v => { G.beginPath(); G.moveTo(70, YD(v)); G.lineTo(c.w - 20, YD(v)); G.stroke(); G.fillText(v.toFixed(1), 60, YD(v) + 7); });
        G.textAlign = 'center'; [90, 95, 100, 105, 110].forEach(v => G.fillText(v, X(v), 500));
        G.strokeStyle = css('--rule'); G.lineWidth = 3.4; G.beginPath(); let st = false;
        this.model.d.forEach((v, i) => { if (v === null) return; const x = X(sc[i]), y = YD(v); st ? G.lineTo(x, y) : G.moveTo(x, y); st = true; }); G.stroke();
        G.fillStyle = css('--net');
        fr.d.forEach((v, i) => { if (v === null || this.model.d[i] === null) return; G.beginPath(); G.arc(X(sc[i]), YD(clamp(v, -0.15, 1.15)), 6.5, 0, 6.3); G.fill(); });
        $('#learn-step', this.slide).textContent = fr.step.toLocaleString('en-US'); $('#learn-price', this.slide).textContent = fmt(fr.price, 2);
    },
    step(k, prev) {
        if (!this.M) return; const A = this.anim; A.stop(); const last = this.frames.length - 1;
        if (k === 0) this.draw(0);
        else if (k === 1 && prev < 1) A.tween(9000, t => this.draw(t * last), null, t => t);
        else this.draw(last);
    },
    leave() { this.anim.stop(); },
    redraw() { this.draw(this.f); },
};

/* ---------- 05 fair fight: how much of the edge is the minimum-variance formula ---------- */
VIZ['s-fair'] = {
    init(slide) {
        this.anim = new Anim(); const R = DATA.heston.rows;
        const v = this.v = { bs: R.bs_delta.cvar95[0], mv: R.mv_delta.cvar95[0], net: R.deep_prev_true.cvar95[0] };
        /* number line */
        const { s, w } = makeSvg($('#fair-line', slide)); const lo = Math.floor(v.net * 10 - 2) / 10, hi = Math.ceil(v.bs * 10 + 1) / 10, X = scaleLin(lo, hi, 120, w - 60), y = 214;
        svgEl('line', { x1: X(lo), x2: X(hi), y1: y, y2: y, style: 'stroke:var(--muted);stroke-width:2' }, s);
        for (let t = lo; t <= hi + 1e-9; t += 0.1) { const major = Math.abs(t * 10 % 2) < 1e-6 || Math.abs(t * 10 % 2 - 2) < 1e-6; svgEl('line', { x1: X(t), x2: X(t), y1: y, y2: y + (major ? 14 : 7), style: 'stroke:var(--muted)' }, s); if (major) svgEl('text', { x: X(t), y: y + 42, 'text-anchor': 'middle' }, s, t.toFixed(1)); }
        TXT(s, X(lo), y + 80, '← 越小越好 · CVaR 95%（无交易成本）', '← lower is better · CVaR 95% (no trading cost)', { class: 'lbl', style: 'fill:var(--muted)' });
        const marker = (val, colour, zh, en, up) => { const g = svgEl('g', {}, s); svgEl('line', { x1: X(val), x2: X(val), y1: y - 64, y2: y, style: `stroke:var(${colour});stroke-width:4` }, g); svgEl('circle', { cx: X(val), cy: y, r: 11, style: `fill:var(${colour})` }, g); TXT(g, X(val), y - 110, zh, en, { 'text-anchor': 'middle', class: 'lbl', style: `fill:var(${colour})` }); svgEl('text', { x: X(val), y: y - 76, 'text-anchor': 'middle', class: 'big', style: `fill:var(${colour})` }, g, val.toFixed(2)); return g; };
        marker(v.bs, '--ref', 'BS delta', 'BS delta'); marker(v.net, '--net', '网络', 'network');
        this.mv = marker(v.mv, '--rule', '最小方差 delta（解析公式）', 'minimum-variance delta'); this.mv.style.transition = 'opacity .8s, transform .8s cubic-bezier(.16,1,.3,1)';
        const br = (a, b, yy, colour) => svgEl('path', { d: `M${X(a)} ${yy + 12} V${yy} H${X(b)} V${yy + 12}`, fill: 'none', style: `stroke:var(${colour});stroke-width:3` }, s);
        this.total = svgEl('g', { style: 'transition:opacity .6s' }, s); this.total.appendChild(br(v.bs, v.net, 52, '--ink'));
        svgEl('text', { x: (X(v.bs) + X(v.net)) / 2, y: 38, 'text-anchor': 'middle', class: 'big' }, this.total, signed(pct(v.net, v.bs)) + '%');
        this.split = svgEl('g', { style: 'transition:opacity .8s', opacity: 0 }, s); this.split.appendChild(br(v.bs, v.mv, 52, '--rule')); this.split.appendChild(br(v.mv, v.net, 52, '--net'));
        TXT(this.split, (X(v.bs) + X(v.mv)) / 2, 38, `公式 ${signed(pct(v.mv, v.bs))}%`, `formula ${signed(pct(v.mv, v.bs))}%`, { 'text-anchor': 'middle', class: 'big', style: 'fill:var(--rule)' });
        TXT(this.split, (X(v.mv) + X(v.net)) / 2 - 30, 38, `学习 ${signed(pct(v.net, v.mv))}%`, `learning ${signed(pct(v.net, v.mv))}%`, { 'text-anchor': 'middle', class: 'big', style: 'fill:var(--net)' });
        /* why: price down <-> variance up, so hold fewer shares */
        const W = makeSvg($('#fair-why', slide)), sw = W.s, d = DATA.paths.demo[1];
        svgEl('rect', { x: 0, y: 0, width: W.w, height: W.h, rx: 14, style: 'fill:color-mix(in srgb, var(--panel) 80%, transparent);stroke:var(--line)' }, sw);
        TXT(sw, 28, 44, '股价与波动率负相关（ρ = −0.7）', 'Price–volatility correlation ρ = −0.7', { class: 'lbl' });
        const sx = scaleLin(0, 30, 28, 380), smin = Math.min(...d.S), smax = Math.max(...d.S), vmax = Math.max(...d.V);
        svgEl('path', { d: pathD(d.S.map((q, k) => [sx(k), 70 + (smax - q) / (smax - smin) * 80])), fill: 'none', style: 'stroke:var(--ink);stroke-width:2.6' }, sw);
        svgEl('path', { d: pathD(d.V.map((q, k) => [sx(k), 270 - q / vmax * 90])), fill: 'none', style: 'stroke:var(--loss);stroke-width:2.6' }, sw);
        TXT(sw, 388, 150, '股价', 'price'); TXT(sw, 388, 262, '方差', 'variance', { style: 'fill:var(--loss)' });
        const t0 = DATA.heston.t0, bx = 520, bar = (yy, val, colour, zh, en) => { TXT(sw, bx, yy - 12, zh, en); svgEl('rect', { x: bx, y: yy, width: 250 * val, height: 20, rx: 4, style: `fill:var(${colour})` }, sw); svgEl('text', { x: bx + 250 * val + 12, y: yy + 18, class: 'big', style: `fill:var(${colour})` }, sw, val.toFixed(2)); };
        TXT(sw, bx, 44, '期初持股数量', 'initial stock position', { class: 'lbl' });
        bar(102, t0.bs, '--ref', 'BS delta', 'BS delta'); bar(176, t0.mv, '--rule', '最小方差 delta', 'minimum-variance delta'); bar(250, t0.deep, '--net', '网络', 'network');
        /* positions along one path */
        const P = makeSvg($('#fair-pos', slide)), sp = P.s, dm = DATA.paths.demo[0], px = scaleLin(0, 29, 70, P.w - 190), py = scaleLin(0, 1, 250, 70);
        svgEl('rect', { x: 0, y: 0, width: P.w, height: P.h, rx: 14, style: 'fill:color-mix(in srgb, var(--panel) 80%, transparent);stroke:var(--line)' }, sp);
        TXT(sp, 28, 44, '同一条路径上，30 天的持仓', 'Positions along one path, 30 days', { class: 'lbl' });
        [0, 0.5, 1].forEach(q => { svgEl('line', { x1: 70, x2: P.w - 190, y1: py(q), y2: py(q), style: 'stroke:var(--line)' }, sp); svgEl('text', { x: 58, y: py(q) + 7, 'text-anchor': 'end' }, sp, q.toFixed(1)); });
        const tr = (key, colour, dash, zh, en, i) => { const pos = dm[key].pos; svgEl('path', { d: pathD(pos.map((q, k) => [px(k), py(clamp(q, 0, 1.05))])), fill: 'none', style: `stroke:var(${colour});stroke-width:3;${dash ? 'stroke-dasharray:7 7' : ''}` }, sp); const ly = 96 + i * 44; svgEl('line', { x1: P.w - 168, x2: P.w - 130, y1: ly - 7, y2: ly - 7, style: `stroke:var(${colour});stroke-width:4;${dash ? 'stroke-dasharray:7 5' : ''}` }, sp); TXT(sp, P.w - 120, ly, zh, en, { style: `fill:var(${colour})` }); };
        tr('bs_delta', '--ref', true, 'BS delta', 'BS delta', 0); tr('mv_delta', '--rule', false, '公式', 'formula', 1); tr('deep_prev_true_s0', '--net', false, '网络', 'network', 2);
        TXT(sp, 70, 284, '第 1 天', 'day 1'); TXT(sp, P.w - 190, 284, '第 30 天', 'day 30', { 'text-anchor': 'end' });
    },
    step(k) { const on = k >= 2; this.mv.style.opacity = on ? 1 : 0; this.mv.style.transform = on ? 'none' : 'translateY(-40px)'; this.total.style.opacity = on ? 0 : 1; this.split.style.opacity = on ? 1 : 0; this.split.setAttribute('opacity', on ? 1 : 0); },
};

/* ---------- 06 costs and jumps ---------- */
VIZ['s-fair2'] = {
    init(slide) {
        const Hd = DATA.heston, { s, w, h } = makeSvg($('#fair2-cost', slide)), costs = Hd.costs, net = Hd.rows.deep_prev_true.cvar95;
        const all = [...Hd.best_bs, ...Hd.best_mv, ...net], lo = Math.floor(Math.min(...all) * 5 - 1) / 5, hi = Math.ceil(Math.max(...all) * 5) / 5;
        const X = i => 110 + i * (w - 300) / (costs.length - 1), Y = scaleLin(lo, hi, h - 130, 60);
        TXT(s, 0, 30, 'Heston 模型（无跳跃）· CVaR 95%', 'Heston model (no jumps) · CVaR 95%', { class: 'lbl' });
        for (let v = Math.ceil(lo * 2) / 2; v <= hi + 1e-9; v += 0.5) { svgEl('line', { x1: 96, x2: w - 180, y1: Y(v), y2: Y(v), style: 'stroke:var(--line)' }, s); svgEl('text', { x: 84, y: Y(v) + 7, 'text-anchor': 'end' }, s, v.toFixed(1)); }
        costs.forEach((c, i) => svgEl('text', { x: X(i), y: h - 92, 'text-anchor': 'middle' }, s, (c * 100).toFixed(c * 100 < 0.1 && c > 0 ? 2 : c === 0 ? 0 : 1).replace(/\.0$/, '') + '%'));
        TXT(s, X(2.5), h - 54, '每笔交易的成本', 'cost per trade', { 'text-anchor': 'middle' });
        const band = pathD(Hd.best_mv.map((v, i) => [X(i), Y(v)])) + ' ' + net.map((v, i) => [X(i), Y(v)]).reverse().map(p => 'L' + p[0] + ' ' + p[1]).join(' ') + ' Z';
        svgEl('path', { d: band, style: 'fill:color-mix(in srgb, var(--net) 20%, transparent)' }, s);
        const line = (ys, colour, dash, zh, en, dy) => { const p = svgEl('path', { d: pathD(ys.map((v, i) => [X(i), Y(v)])), fill: 'none', style: `stroke:var(${colour});stroke-width:3.6;${dash ? 'stroke-dasharray:9 8' : ''}` }, s); ys.forEach((v, i) => svgEl('circle', { cx: X(i), cy: Y(v), r: 6, style: `fill:var(${colour})` }, s)); const [a, b] = TXT(s, X(costs.length - 1) + 18, Y(ys[ys.length - 1]) + 8 + (dy || 0), zh, en, { class: 'lbl', style: `fill:var(${colour})` }); return p; };
        line(Hd.best_bs, '--ref', true, 'BS 类最优', 'best BS-based', -6); line(Hd.best_mv, '--rule', false, '最小方差类最优', 'best MV-based', 0); line(net, '--net', false, '网络', 'network', 10);
        const e = Hd.edge['deep_prev_true|best_rule'].pct;
        e.forEach((p, i) => svgEl('text', { x: X(i), y: Y(net[i]) + 40, 'text-anchor': 'middle', style: 'fill:var(--net)' }, s, signed(p) + '%'));
        TXT(s, 96, h - 8, '青色数字：网络相对最优规则的差（配对区间均不含零）', 'teal: network vs the best rule (every paired interval excludes zero)', { style: 'fill:var(--muted);font-size:19px' });
        /* jump world */
        const B = DATA.bates, J = makeSvg($('#fair2-jump', slide)), sj = J.s;
        svgEl('rect', { x: 0, y: 0, width: J.w, height: J.h, rx: 14, style: 'fill:color-mix(in srgb, var(--panel) 80%, transparent);stroke:var(--line)' }, sj);
        TXT(sj, 30, 50, 'Bates 模型（有跳跃）· 无成本', 'Bates model (jumps) · no cost', { class: 'lbl' });
        TXT(sj, 30, 84, '跳跃约每年 5 次，平均跳幅 −5%', 'about 5 jumps a year, mean jump −5%');
        if (!B) { TXT(sj, 30, 200, '（结果计算中）', '(results pending)'); return; }
        const rows = [['no_hedge', '--faint', '不对冲', 'no hedge'], ['bs_delta', '--ref', 'BS delta', 'BS delta'], ['mv_delta', '--rule', '最小方差 delta（含跳跃项）', 'minimum-variance delta (with jump term)'], ['deep_prev_true', '--net', '网络', 'network']];
        const vmax = B.rows.no_hedge.cvar95[0], BX = v => 30 + v / vmax * (J.w - 150);
        rows.forEach((r, i) => { const v = B.rows[r[0]].cvar95[0], yy = 150 + i * 96; TXT(sj, 30, yy - 12, r[2], r[3]); svgEl('rect', { x: 30, y: yy, width: BX(v) - 30, height: 30, rx: 5, style: `fill:var(${r[1]})` }, sj); svgEl('text', { x: BX(v) + 14, y: yy + 25, class: 'big', style: `fill:var(${r[1]})` }, sj, v.toFixed(2)); });
        const bs = B.rows.bs_delta.cvar95[0], mv = B.rows.mv_delta.cvar95[0], nt = B.rows.deep_prev_true.cvar95[0];
        TXT(sj, 30, 548, `公式 ${signed(pct(mv, bs))}%`, `formula ${signed(pct(mv, bs))}%`, { class: 'big', style: 'fill:var(--rule)' });
        TXT(sj, 330, 548, `学习 ${signed(pct(nt, mv))}%`, `learning ${signed(pct(nt, mv))}%`, { class: 'big', style: 'fill:var(--net)' });
        TXT(sj, 30, 590, `网络相对 BS delta 合计 ${signed(pct(nt, bs))}%`, `network vs BS delta in total ${signed(pct(nt, bs))}%`);
    },
};

/* ---------- 04 five experiments: one small chart per card ---------- */
VIZ['s-score'] = {
    init(slide) {
        const Rp = DATA.repl, box = id => { const host = $('#' + id, slide); host.innerHTML = ''; const w = host.clientWidth || 282, h = host.clientHeight || 300; return { s: svgEl('svg', { viewBox: `0 0 ${w} ${h}` }, host), w, h }; };
        /* 1: price on a short number line */
        { const { s, w, h } = box('card-1'), X = scaleLin(1.925, 1.965, 16, w - 16), y = 190;
          svgEl('line', { x1: 8, x2: w - 8, y1: y, y2: y, style: 'stroke:var(--muted)' }, s);
          [1.93, 1.94, 1.95, 1.96].forEach(v => { svgEl('line', { x1: X(v), x2: X(v), y1: y, y2: y + 8, style: 'stroke:var(--muted)' }, s); svgEl('text', { x: X(v), y: y + 32, 'text-anchor': 'middle' }, s, v.toFixed(2)); });
          const pin = (v, colour, zh, en, top) => { svgEl('line', { x1: X(v), x2: X(v), y1: top + 10, y2: y, style: `stroke:var(${colour});stroke-width:3` }, s); svgEl('circle', { cx: X(v), cy: y, r: 7, style: `fill:var(${colour})` }, s); TXT(s, X(v), top, zh, en, { 'text-anchor': 'middle', style: `fill:var(${colour})` }); };
          pin(1.94, '--ref', '论文', 'paper', 40); pin(DATA.ablation.b4096_cvar50.model.mean, '--rule', '模型对冲', 'model hedge', 118); pin(DATA.ablation.b4096_cvar50.test.mean, '--net', '我们', 'ours', 78); }
        /* 2: position against spot on day 15 */
        { const { s, w, h } = box('card-2'), M = DATA.movie; if (M) { const sc = M.s_centres, X = scaleLin(sc[0], sc[sc.length - 1], 10, w - 10), Y = scaleLin(0, 1, h - 40, 30), fin = M.frames[M.frames.length - 1].delta_stock;
          svgEl('path', { d: pathD(M.model.delta_stock.map((v, i) => (v === null ? null : [X(sc[i]), Y(v)])).filter(Boolean)), fill: 'none', style: 'stroke:var(--rule);stroke-width:3' }, s);
          fin.forEach((v, i) => { if (v !== null && M.model.delta_stock[i] !== null) svgEl('circle', { cx: X(sc[i]), cy: Y(v), r: 3.6, style: 'fill:var(--net)' }, s); });
          TXT(s, 10, h - 8, '股价低', 'low price'); TXT(s, w - 10, h - 8, '股价高', 'high price', { 'text-anchor': 'end' }); TXT(s, 10, 22, '持仓', 'position'); } }
        /* 3: hedging error of the two strategies */
        { const { s, w, h } = box('card-3'), A = Rp.risk_aversion, X = scaleLin(-2, 2, 6, w - 6), base = h - 62, mx = Math.max(...A.es50.hist);
          const outline = (hh, colour, fill) => { const pts = []; hh.forEach((v, i) => { const x = A.x0 + i * A.dx; if (x < -2 || x >= 2) return; pts.push([X(x), base - v / mx * (base - 14)], [X(x + A.dx), base - v / mx * (base - 14)]); }); svgEl('path', { d: pathD(pts) + ` L${pts[pts.length - 1][0]} ${base} L${pts[0][0]} ${base} Z`, style: `fill:${fill};stroke:var(${colour});stroke-width:2.4` }, s); };
          outline(A.es50.hist, '--net', 'color-mix(in srgb, var(--net) 18%, transparent)'); outline(A.es99.hist, '--ink', 'none');
          svgEl('line', { x1: 6, x2: w - 6, y1: base, y2: base, style: 'stroke:var(--muted)' }, s);
          TXT(s, 6, base + 26, '← 亏损', '← loss'); TXT(s, w - 6, base + 26, '盈利 →', 'gain →', { 'text-anchor': 'end' });
          TXT(s, 6, h - 6, `最坏 1% 的平均损失：${A.es50.es99.toFixed(2)} → ${A.es99.es99.toFixed(2)}`, `CVaR 99%: ${A.es50.es99.toFixed(2)} → ${A.es99.es99.toFixed(2)}`, { style: 'fill:var(--ink)' });
          TXT(s, w - 6, 22, 'CVaR 50%', 'CVaR 50%', { 'text-anchor': 'end', style: 'fill:var(--net)' }); TXT(s, w - 6, 46, 'CVaR 99%', 'CVaR 99%', { 'text-anchor': 'end', style: 'fill:var(--ink)' }); }
        /* 4: with / without the previous position, paper and ours */
        { const { s, w, h } = box('card-4'), base = h - 66, Y = v => base - v / 7 * (base - 30), bw = 46, P = Rp.position_input;
          [[24, 5.51, '--ref'], [24 + bw + 6, 6.74, '--ref'], [w / 2 + 14, P.true, '--net'], [w / 2 + 14 + bw + 6, P.false, '--net']].forEach(([x, v, c], i) => { svgEl('rect', { x, y: Y(v), width: bw, height: base - Y(v), rx: 4, style: `fill:var(${c});opacity:${i % 2 ? 0.55 : 1}` }, s); svgEl('text', { x: x + bw / 2, y: Y(v) - 8, 'text-anchor': 'middle', style: `fill:var(${c})` }, s, v.toFixed(2)); });
          svgEl('line', { x1: 8, x2: w - 8, y1: base, y2: base, style: 'stroke:var(--muted)' }, s);
          TXT(s, 24 + bw + 3, base + 26, '论文', 'paper', { 'text-anchor': 'middle' }); TXT(s, w / 2 + 14 + bw + 3, base + 26, '我们', 'ours', { 'text-anchor': 'middle' });
          TXT(s, w / 2, h - 2, '深色：输入上期持仓', 'dark: position input', { 'text-anchor': 'middle', style: 'font-size:17px' }); }
        /* 5: price increment over the risk-neutral price against cost, log-log; the paper's points (hollow) and ours */
        { const { s, w, h } = box('card-5'), C = Rp.cost_power.bs, lx = C.cost.map(Math.log), ly = (C.inc_q || C.inc).map(Math.log), py = (C.paper_inc || []).map(Math.log);
          const X = scaleLin(lx[0] - 0.2, lx[lx.length - 1] + 0.2, 14, w - 14), Y = scaleLin(ly[0] - 0.5, ly[0] + (lx[lx.length - 1] - lx[0]) + 0.25, h - 44, 40);
          const ref = (slope, colour, zh, en, dy) => { const x0 = lx[0], x1 = lx[lx.length - 1], y0 = ly[0]; svgEl('line', { x1: X(x0), y1: Y(y0), x2: X(x1), y2: Y(y0 + slope * (x1 - x0)), style: `stroke:var(${colour});stroke-width:2;stroke-dasharray:6 6` }, s); TXT(s, X(x1) - 4, Y(y0 + slope * (x1 - x0)) + dy, zh, en, { 'text-anchor': 'end', style: `fill:var(${colour})` }); };
          ref(1, '--muted', '线性', 'linear', -12);
          svgEl('path', { d: pathD(lx.map((x, i) => [X(x), Y(ly[i])])), fill: 'none', style: 'stroke:var(--net);stroke-width:3' }, s);
          py.forEach((y, i) => svgEl('circle', { cx: X(lx[i]), cy: Y(y), r: 10, style: 'fill:none;stroke:var(--ref);stroke-width:2.5' }, s));
          lx.forEach((x, i) => svgEl('circle', { cx: X(x), cy: Y(ly[i]), r: 5, style: 'fill:var(--net)' }, s));
          TXT(s, w - 10, h - 78, '圆圈：论文图中的点', 'rings: paper', { 'text-anchor': 'end', style: 'fill:var(--ref)' });
          TXT(s, w - 10, h - 52, '实心：我们', 'dots: ours', { 'text-anchor': 'end', style: 'fill:var(--net)' });
          TXT(s, 14, h - 8, '成本 →（每格翻一倍）', 'cost, doubling →'); TXT(s, 14, 20, '价格增量 ↑', 'price increase ↑'); }
    },
};

/* ---------- 05 finding 1: what the paper leaves out ---------- */
VIZ['s-find1'] = {
    init(slide) {
        const Rp = DATA.repl, host = $('#f1-bn', slide); host.innerHTML = '';
        const w = host.clientWidth || 480, h = host.clientHeight || 150, s = svgEl('svg', { viewBox: `0 0 ${w} ${h}` }, host);
        const X = scaleLin(1.9, 2.8, 170, w - 96), yA = 40, yB = 96;
        [2.0, 2.4, 2.8].forEach(v => { svgEl('line', { x1: X(v), x2: X(v), y1: 16, y2: 118, style: 'stroke:var(--line)' }, s); svgEl('text', { x: X(v), y: h - 4, 'text-anchor': 'middle' }, s, v.toFixed(1)); });
        TXT(s, 0, yA + 7, '直接评估', 'as trained', { style: 'fill:var(--ref)' }); TXT(s, 0, yB + 7, '重新估计后', 're-estimated', { style: 'fill:var(--net)' });
        Rp.bn_seeds.forEach((b, i) => {
            const off = b.running > 2.8, xa = off ? w - 76 : X(b.running), ya = yA + (i % 2 ? 7 : -7) * (b.running < 2.1 ? 1 : 0);
            svgEl('line', { x1: xa, y1: ya, x2: X(b.recal), y2: yB, style: 'stroke:var(--line);stroke-width:1.5' }, s);
            svgEl('circle', { cx: xa, cy: ya, r: 8, style: 'fill:var(--ref)' }, s);
            if (off) svgEl('text', { x: w - 62, y: ya + 7, style: 'fill:var(--ref)' }, s, '→ ' + Math.round(b.running));
            svgEl('circle', { cx: X(b.recal) + (i - 2) * 7, cy: yB, r: 8, style: 'fill:var(--net);opacity:.9' }, s);
        });
        if (Rp.contswap) $('#f1-cheat', slide).textContent = signed(Rp.contswap.price.reduce((a, b) => a + b, 0) / Rp.contswap.price.length, 2);
    },
};

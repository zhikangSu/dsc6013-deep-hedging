/* ===========================================
   VISUALS, PART B: real data, the reality check, the hidden variable,
   number bindings and the tables on the backup slides
   =========================================== */

/* ---------- 07 data: 75 snapshot days, the split, the volatility regime ---------- */
VIZ['s-data'] = {
    init(slide) {
        const { s, w, h } = makeSvg($('#data-timeline', slide)), days = DATA.btc.days;
        const mi = d => (parseInt(d.slice(0, 4), 10) - 2020) * 12 + parseInt(d.slice(5, 7), 10) - 1, nm = 79;
        const X = m => 70 + m * (w - 150) / nm, base = 300, nmax = Math.max(...days.map(d => d.n)), bw = (w - 150) / nm * 0.62;
        const YI = scaleLin(0.3, 1.2, base, 70);
        TXT(s, 70, 30, '柱：当天的对冲回合数', 'bars: hedging episodes that day', { class: 'lbl' });
        svgEl('line', { x1: 430, x2: 480, y1: 22, y2: 22, style: 'stroke:var(--loss);stroke-width:3' }, s); TXT(s, 492, 30, '线：当天隐含波动率的中位数（右轴）', 'line: median implied volatility that day (right axis)', { class: 'lbl' });
        svgEl('line', { x1: 60, x2: w - 70, y1: base, y2: base, style: 'stroke:var(--muted)' }, s);
        for (let y = 2020; y <= 2026; y++) { svgEl('line', { x1: X((y - 2020) * 12) - 4, x2: X((y - 2020) * 12) - 4, y1: base, y2: base + 10, style: 'stroke:var(--muted)' }, s); svgEl('text', { x: X((y - 2020) * 12), y: base + 34 }, s, y); }
        [0.4, 0.8, 1.2].forEach(v => { svgEl('text', { x: w - 58, y: YI(v) + 7, style: 'fill:var(--loss)' }, s, v.toFixed(1)); svgEl('line', { x1: 60, x2: w - 70, y1: YI(v), y2: YI(v), style: 'stroke:var(--line)' }, s); });
        const fill = { train: 'var(--ref)', val: 'var(--muted)', test: 'var(--ink)', ext: 'var(--ink)', unused: 'var(--faint)' }, op = { train: 0.9, val: 0.7, test: 1, ext: 0.55, unused: 0.35 };
        days.forEach((d, i) => { const hgt = d.n / nmax * 190, r = svgEl('rect', { x: X(mi(d.day)), y: base - hgt, width: bw, height: hgt, rx: 2, style: `fill:${fill[d.role]};opacity:${op[d.role]};transform-box:fill-box;transform-origin:bottom;animation:growY .9s ${(i * 12)}ms both cubic-bezier(.16,1,.3,1)` }, s); });
        this.iv = svgEl('path', { d: pathD(days.map(d => [X(mi(d.day)) + bw / 2, YI(clamp(d.iv, 0.3, 1.25))])), fill: 'none', style: 'stroke:var(--loss);stroke-width:2.6;opacity:.9', pathLength: 1, 'stroke-dasharray': 1, 'stroke-dashoffset': 1 }, s);
        const n = r => days.filter(d => d.role === r).reduce((a, d) => a + d.n, 0), c = r => days.filter(d => d.role === r).length;
        this.br = svgEl('g', { opacity: 0, style: 'transition:opacity .8s' }, s);
        const bracket = (m0, m1, zh, en, colour, row) => { const y = base + 62 + row * 0; svgEl('path', { d: `M${X(m0) - 3} ${y - 10} V${y} H${X(m1) + bw + 3} V${y - 10}`, fill: 'none', style: `stroke:${colour};stroke-width:3` }, this.br); TXT(this.br, (X(m0) + X(m1) + bw) / 2, y + 36, zh[0], en[0], { 'text-anchor': 'middle', class: 'lbl' }); TXT(this.br, (X(m0) + X(m1) + bw) / 2, y + 68, zh[1], en[1], { 'text-anchor': 'middle' }); };
        bracket(0, 30, ['训练', `${c('train')} 天 · ${n('train').toLocaleString('en-US')} 个回合`], ['train', `${c('train')} days · ${n('train').toLocaleString('en-US')} episodes`], 'var(--ref)', 0);
        bracket(40, 43, ['验证', `${c('val')} 天`], ['validate', `${c('val')} days`], 'var(--muted)', 0);
        bracket(44, 59, ['测试（Kumar 的窗口）', `${c('test')} 天 · ${n('test').toLocaleString('en-US')} 个回合`], ['test (Kumar’s window)', `${c('test')} days · ${n('test').toLocaleString('en-US')} episodes`], 'var(--ink)', 0);
        bracket(60, 78, ['谁都没碰过的数据', `${c('ext')} 天 · ${n('ext').toLocaleString('en-US')} 个回合`], ['untouched data', `${c('ext')} days · ${n('ext').toLocaleString('en-US')} episodes`], 'var(--ink)', 0);
    },
    step(k, prev) { this.br.style.opacity = k >= 1 ? 1 : 0; this.br.setAttribute('opacity', k >= 1 ? 1 : 0); this.iv.style.transition = k >= 1 && prev < 1 ? 'stroke-dashoffset 1.6s ease' : 'none'; this.iv.setAttribute('stroke-dashoffset', k >= 1 ? 0 : 1); this.iv.style.strokeDashoffset = k >= 1 ? 0 : 1; },
};

/* ---------- 08 the reality check: paired differences to the delta hedge ---------- */
VIZ['s-real'] = {
    GROUPS: [['rule', '规则', '', 'Rule', ''], ['scratch', '只用真实数据', '从零训练', 'Trained on', 'real data only'], ['finetune', '模拟器预训练', '+ 真实数据微调', 'Pretrained in simulator,', 'then fine-tuned'], ['zeroshot', '模拟器预训练', '直接拿来用', 'Pretrained in simulator,', 'used as is']],
    init(slide) {
        this.anim = new Anim(); const { s, w, h } = makeSvg($('#real-forest', slide)); this.s = s;
        const W = DATA.btc.windows, K = W.kumar; this.W = W;
        const PX0 = 740, PX1 = 1430, lo = -20, hi = 110; const X = this.X = v => PX0 + (clamp(v, lo, hi) - lo) / (hi - lo) * (PX1 - PX0);
        const top = 78; this.rows = []; let y = top + 8;
        // header chip for the window
        this.chip = svgEl('g', {}, s);
        this.chipT = TXT(this.chip, 0, 30, '', '', { class: 'lbl' });
        TXT(s, w, 30, '最坏 5% 的平均损失比 delta 对冲高多少（越靠右越差）', 'CVaR 95% relative to the delta hedge (further right = worse)', { 'text-anchor': 'end' });
        for (let v = lo; v <= hi; v += 20) { if (v === lo) continue; svgEl('line', { x1: X(v), x2: X(v), y1: top - 6, y2: h - 14, style: `stroke:var(${v === 0 ? '--ink' : '--line'});stroke-width:${v === 0 ? 2.5 : 1}` }, s); if (v !== 0) svgEl('text', { x: X(v), y: top - 14, 'text-anchor': 'middle' }, s, (v > 0 ? '+' : '−') + Math.abs(v) + '%'); }
        this.zero = TXT(s, X(0) + 8, top - 14, '', '', { 'text-anchor': 'end', style: 'fill:var(--ink)' });
        this.groups = {};
        this.GROUPS.forEach(([g, z1, z2, e1, e2], gi) => {
            const rows = K.groups[g].filter(r => g !== 'rule' || r.key === 'ww(lam=60)');
            const gEl = svgEl('g', { opacity: 0, style: 'transition:opacity .7s' }, s); this.groups[g] = gEl;
            const y0 = y, gh = rows.length * 37, colour = g === 'rule' ? '--rule' : '--net';
            svgEl('line', { x1: 322, x2: 322, y1: y0 + 2, y2: y0 + gh - 8, style: `stroke:var(${colour});stroke-width:4` }, gEl);
            const mid = y0 + gh / 2 - 2;
            if (z2) { TXT(gEl, 304, mid - 6, z1, e1, { 'text-anchor': 'end', class: 'lbl' }); TXT(gEl, 304, mid + 26, z2, e2, { 'text-anchor': 'end', class: 'lbl' }); } else TXT(gEl, 304, mid + 9, z1, e1, { 'text-anchor': 'end', class: 'lbl' });
            rows.forEach(r => {
                const cy = y + 14, o = { g, key: r.key, cy, cur: { pct: 0, lo: 0, hi: 0 } };
                TXT(gEl, 344, cy + 8, r.zh, r.en, { style: 'fill:var(--ink);font-family:var(--font-body);font-size:24px' });
                o.wh = svgEl('line', { y1: cy, y2: cy, style: `stroke:var(${colour});stroke-width:3;opacity:.75` }, gEl);
                o.c0 = svgEl('line', { y1: cy - 7, y2: cy + 7, style: `stroke:var(${colour});stroke-width:3;opacity:.75` }, gEl); o.c1 = svgEl('line', { y1: cy - 7, y2: cy + 7, style: `stroke:var(${colour});stroke-width:3;opacity:.75` }, gEl);
                o.dot = svgEl('circle', { cy, r: 9, style: `fill:var(${colour})` }, gEl);
                o.val = svgEl('text', { x: PX1 + 24, y: cy + 8, class: 'big', style: 'font-size:25px' }, gEl, '');
                o.ci = svgEl('text', { x: PX1 + 124, y: cy + 8, style: 'font-size:19px' }, gEl, '');
                this.rows.push(o); y += 37;
            });
            y += 22;
        });
        this.win = 'kumar'; this.place(this.target('kumar'), 1); this.setChip('kumar');
    },
    target(win) { const out = {}; this.GROUPS.forEach(([g]) => (this.W[win].groups[g] || []).forEach(r => { out[g + '|' + r.key] = r; })); return out; },
    place(tg, t, from, only) {
        this.rows.forEach(o => {
            if (only && o.g !== only) return;
            const r = tg[o.g + '|' + o.key]; if (!r) return; const f = from ? from[o.g + '|' + o.key] : { pct: 0, lo: 0, hi: 0 };
            const p = lerp(f.pct, r.pct, t), a = lerp(f.lo, r.lo, t), b = lerp(f.hi, r.hi, t), X = this.X;
            o.dot.setAttribute('cx', X(p)); o.wh.setAttribute('x1', X(a)); o.wh.setAttribute('x2', X(b)); o.c0.setAttribute('x1', X(a)); o.c0.setAttribute('x2', X(a)); o.c1.setAttribute('x1', X(b)); o.c1.setAttribute('x2', X(b));
            o.c1.style.opacity = b > 110 ? 0 : 0.75;
            o.val.textContent = signed(p) + '%'; o.ci.textContent = '[' + signed(a, 0) + ', ' + signed(b, 0) + ']';
            const worse = a > 0, better = b < 0; o.val.style.fill = worse ? 'var(--loss)' : better ? 'var(--ok)' : 'var(--muted)';
            o.cur = { pct: p, lo: a, hi: b };
        });
    },
    setChip(win) {
        const Wd = this.W[win], zh = win === 'kumar' ? 'Kumar 的测试窗口' : '谁都没碰过的数据', en = win === 'kumar' ? 'Kumar’s test window' : 'Untouched data';
        this.chipT[0].textContent = `${zh} · ${Wd.period} · ${Wd.days} 天 · ${Wd.episodes.toLocaleString('en-US')} 个回合`;
        this.chipT[1].textContent = `${en} · ${Wd.period} · ${Wd.days} days · ${Wd.episodes.toLocaleString('en-US')} episodes`;
        this.chipT.forEach(t => { t.style.fill = win === 'kumar' ? 'var(--ink)' : 'var(--rule)'; });
        this.zero[0].textContent = `delta 对冲 = ${Math.round(Wd.delta_cvar)} 美元`; this.zero[1].textContent = `delta hedge = ${Math.round(Wd.delta_cvar)} USD`;
    },
    step(k, prev) {
        const A = this.anim; A.stop(); const order = ['rule', 'scratch', 'finetune', 'zeroshot'];
        order.forEach((g, i) => { const on = k >= i + 1; this.groups[g].style.opacity = on ? 1 : 0; this.groups[g].setAttribute('opacity', on ? 1 : 0); });
        const win = k >= 5 ? 'ext' : 'kumar', tg = this.target(win);
        if (win !== this.win) {
            const from = {}; this.rows.forEach(o => { from[o.g + '|' + o.key] = Object.assign({}, o.cur); });
            this.win = win; this.setChip(win); A.tween(1400, t => this.place(tg, t, from));
        } else if (k >= 1 && k <= 4 && k > prev) { this.place(tg, 1); A.tween(1100, t => this.place(tg, t, null, order[k - 1]), null, easeOut); }
        else this.place(tg, 1);
    },
    leave() { this.anim.stop(); },
};

/* ---------- 09 why: independent simulated paths versus 27 days that move together; distance from delta ---------- */
VIZ['s-why'] = {
    init(slide) {
        this.anim = new Anim(); this.host = $('#why-dots', slide); this.cv = makeCanvas(this.host); this.k = 0; this.t = 0;
        const o = makeSvg(this.host).s;
        TXT(o, 0, 34, '模拟器：每步 4096 条互不相关的新路径', 'Simulator: 4,096 unrelated fresh paths per step', { class: 'lbl' });
        this.count = svgEl('text', { x: 0, y: 444, class: 'big', style: 'fill:var(--ref);font-size:34px' }, o, '');
        TXT(o, 250, 442, '条独立路径', 'independent paths');
        const tr = DATA.btc.days.filter(d => d.role === 'train'); this.tr = tr; const n = tr.reduce((a, d) => a + d.n, 0).toLocaleString('en-US');
        TXT(o, 560, 34, `真实数据：${tr.length} 天，${n} 个回合`, `Real data: ${tr.length} days, ${n} episodes`, { class: 'lbl' });
        this.cap = svgEl('g', { opacity: 0, style: 'transition:opacity .8s' }, o);
        TXT(this.cap, 560, 442, '同一天的期权押同一条比特币走势：一起涨，一起跌', 'options on one day ride one Bitcoin path: they move together', { style: 'fill:var(--rule)' });
        let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
        this.left = []; for (let i = 0; i < 1100; i++) this.left.push({ x: rnd() * 480, y: 66 + rnd() * 320, p: rnd() * 6.28, q: rnd() * 6.28, s: 0.6 + rnd() * 1.2, a: rnd() });
        this.cl = tr.map((d, i) => { const cx = 592 + (i % 9) * 62, cy = 116 + Math.floor(i / 9) * 112, m = Math.round(d.n / 7), pts = []; for (let j = 0; j < m; j++) { const r = 25 * Math.sqrt(rnd()), a = rnd() * 6.28; pts.push([r * Math.cos(a), r * Math.sin(a)]); } return { cx, cy, pts, p: rnd() * 6.28, w: 0.7 + rnd() * 0.8 }; });
        /* scatter: the further a network strays from delta, the worse its tail */
        const host2 = $('#why-scatter', slide), S = makeSvg(host2), sv = S.s, B = DATA.btc.bias; this.sc = sv;
        if (!B) return;
        const X = scaleLin(0, 0.105, 86, S.w - 16), Y = scaleLin(-20, 78, S.h - 62, 54);
        TXT(sv, 0, 30, '离 delta 越远，尾部越差', 'The further from delta, the worse the tail', { class: 'lbl' });
        [0, 25, 50, 75].forEach(v => { svgEl('line', { x1: 86, x2: S.w - 16, y1: Y(v), y2: Y(v), style: `stroke:var(${v === 0 ? '--muted' : '--line'})` }, sv); svgEl('text', { x: 76, y: Y(v) + 7, 'text-anchor': 'end' }, sv, (v > 0 ? '+' : '') + v + '%'); });
        [0, 0.05, 0.1].forEach(v => svgEl('text', { x: X(v), y: S.h - 30, 'text-anchor': 'middle' }, sv, v.toFixed(2)));
        TXT(sv, (86 + S.w - 16) / 2, S.h - 2, '持仓离 delta 的平均距离（份）', 'mean distance of the position from delta (shares)', { 'text-anchor': 'middle' });
        const sx = B.points.reduce((a, q) => a + q.absdev * q.absdev, 0), sxy = B.points.reduce((a, q) => a + q.absdev * q.pct, 0); this.slope = sxy / sx;
        this.fit = svgEl('line', { x1: X(0), y1: Y(0), x2: X(0.1), y2: Y(this.slope * 0.1), style: 'stroke:var(--muted);stroke-width:2;stroke-dasharray:6 7;opacity:0;transition:opacity .8s' }, sv);
        const tint = { zeroshot: 'var(--net)', finetune: 'color-mix(in srgb, var(--net) 55%, var(--rule))', scratch: 'var(--loss)' };
        this.pts = B.points.map(q => ({ g: q.group, el: svgEl('circle', { cx: X(q.absdev), cy: Y(clamp(q.pct, -20, 78)), r: 10, style: `fill:${tint[q.group]};opacity:0;transition:opacity .6s, transform .6s cubic-bezier(.16,1,.3,1);transform-box:fill-box;transform-origin:center;transform:scale(.2)` }, sv) }));
        this.tags = svgEl('g', { style: 'opacity:0;transition:opacity .8s' }, sv);
        const lab = (g, zh, en, dx, dy) => { const qs = B.points.filter(q => q.group === g), mx = qs.reduce((a, q) => a + q.absdev, 0) / qs.length, my = qs.reduce((a, q) => a + q.pct, 0) / qs.length; TXT(this.tags, X(mx) + dx, Y(my) + dy, zh, en, { style: `fill:${tint[g]};font-family:var(--font-body);font-size:23px` }); };
        lab('zeroshot', '模拟器学的，直接用', 'simulator-trained, as is', -30, 52); lab('finetune', '再用真实数据微调', 'then fine-tuned', 66, 16); lab('scratch', '只用真实数据训练', 'real data only', -250, -30);
    },
    draw(t, grow) {
        const { g, w, h } = this.cv; g.clearRect(0, 0, w, h); this.t = t;
        g.fillStyle = css('--ref');
        const nShow = Math.floor(this.left.length * clamp(t / 3.5, 0.04, 1));
        for (let i = 0; i < nShow; i++) { const d = this.left[i]; g.globalAlpha = 0.35 + 0.5 * d.a; g.beginPath(); g.arc(d.x + 5 * Math.sin(t * d.s + d.p), d.y + 5 * Math.cos(t * d.s * 0.9 + d.q), 2.1, 0, 6.3); g.fill(); }
        this.count.textContent = Math.round(32768000 * clamp(t / 3.5, 0, 1)).toLocaleString('en-US');
        g.globalAlpha = 1; g.strokeStyle = css('--line'); g.beginPath(); g.moveTo(520, 60); g.lineTo(520, 400); g.stroke();
        g.fillStyle = css('--ink');
        this.cl.forEach(c => {
            const ox = 9 * Math.sin(t * c.w + c.p) * grow, oy = 8 * Math.cos(t * c.w * 0.8 + c.p) * grow;
            if (grow < 1) { g.globalAlpha = 1 - grow; g.beginPath(); g.arc(c.cx, c.cy, 12, 0, 6.3); g.fill(); }
            if (grow > 0) { g.globalAlpha = 0.85 * grow; c.pts.forEach(p => { g.beginPath(); g.arc(c.cx + p[0] * grow + ox, c.cy + p[1] * grow + oy, 2, 0, 6.3); g.fill(); }); }
        });
        g.globalAlpha = 1;
    },
    step(k, prev) {
        const A = this.anim; A.stop(); this.k = k; this.cap.style.opacity = k >= 1 ? 1 : 0; this.cap.setAttribute('opacity', k >= 1 ? 1 : 0);
        if (this.pts) { const order = { zeroshot: 0, finetune: 1, scratch: 2 }; this.pts.forEach(p => { const on = k >= 2; p.el.style.transitionDelay = (on && prev < 2 ? 250 + order[p.g] * 550 : 0) + 'ms'; p.el.style.opacity = on ? 0.95 : 0; p.el.style.transform = on ? 'scale(1)' : 'scale(.2)'; }); this.fit.style.opacity = k >= 2 ? 0.9 : 0; this.fit.style.transitionDelay = (k >= 2 && prev < 2 ? 1900 : 0) + 'ms'; this.tags.style.opacity = k >= 2 ? 1 : 0; this.tags.style.transitionDelay = (k >= 2 && prev < 2 ? 1500 : 0) + 'ms'; }
        let grow = k >= 1 ? (prev < 1 && k === 1 ? 0 : 1) : 0; const t0 = k === 0 && prev < 0 ? 0 : 3.5;
        if (PRINT) { this.draw(3.5, k >= 1 ? 1 : 0); return; }
        A.loop((t, dt) => { if (k >= 1 && grow < 1) grow = Math.min(1, grow + dt / 1.2); this.draw(t + t0, easeInOut(grow)); });
    },
    leave() { this.anim.stop(); },
    redraw() { this.draw(this.t, this.k >= 1 ? 1 : 0); },
};

/* ===========================================
   NUMBER BINDINGS: data-bind="path.to.value" and data-calc="name"
   =========================================== */
const rng = (xs, d = 0, plus = true) => { const a = Math.min(...xs), b = Math.max(...xs), f = v => (plus ? signed(v, d) : Math.abs(v).toFixed(d)) + '%'; return L(`${f(a)} 到 ${f(b)}`, `${f(a)} to ${f(b)}`); };
const CALC = {
    h_edge_bs: () => Math.round(Math.abs(DATA.heston.edge['deep_prev_true|bs_delta'].pct[0])) + '%',
    h_formula_pct: () => { const v = Math.abs(DATA.heston.edge['mv_delta|bs_delta'].pct[0]).toFixed(1); return L(`${v} 个百分点`, `${v} points`); },
    h_learn_pct: () => Math.abs(DATA.heston.edge['deep_prev_true|best_rule'].pct[0]).toFixed(1) + '%',
    h_edge_range: () => rng(DATA.heston.edge['deep_prev_true|best_rule'].pct.map(Math.abs), 1, false),
    b_edge_bs: () => (DATA.bates ? Math.round(Math.abs(DATA.bates.edge['deep_prev_true|bs_delta'].pct[0])) + '%' : '39%'),
    b_learn_pct: () => (DATA.bates ? Math.abs(DATA.bates.edge['deep_prev_true|mv_delta'].pct[0]).toFixed(1) + '%' : '…'),
    mis_pct: () => (DATA.heston_in_bates ? Math.round(DATA.heston_in_bates.edge['deep_prev_true|best_rule'].pct[0]) + '%' : '…'),
    n_days: () => DATA.btc.days.length,
    n_eps: () => DATA.btc.days.reduce((a, d) => a + d.n, 0).toLocaleString('en-US'),
    n_test: () => DATA.heston.n_test.toLocaleString('en-US'),
    kc_scratch: () => { const g = DATA.btc.windows.kumar_cost_test.groups.scratch; return rng(g.filter(r => r.key !== 'band').map(r => r.pct)) + L(`（区间网络 ${signed(g.find(r => r.key === 'band').pct)}%）`, ` (band network ${signed(g.find(r => r.key === 'band').pct)}%)`); },
    kc_ft: () => { const g = DATA.btc.windows.kumar_cost_test.groups.finetune; return rng(g.filter(r => r.key !== 'band').map(r => r.pct)) + L(`（区间网络 ${signed(g.find(r => r.key === 'band').pct)}%）`, ` (band network ${signed(g.find(r => r.key === 'band').pct)}%)`); },
    kc_zs: () => rng(DATA.btc.windows.kumar_cost_test.groups.zeroshot.map(r => r.pct)),
    bn_running: () => { const a = DATA.ablation.b4096_cvar50.running; return L(`${a.min.toFixed(2)} 到 ${Math.round(a.max)}`, `${a.min.toFixed(2)} to ${Math.round(a.max)}`); },
    bn_recal: () => { const a = DATA.ablation.b4096_cvar50.recal; return L(`${a.min.toFixed(2)} 到 ${a.max.toFixed(2)}`, `${a.min.toFixed(2)} to ${a.max.toFixed(2)}`); },
    cheat_pnl: () => { const c = DATA.repl && DATA.repl.contswap; return c ? (c.mean_pnl.reduce((a, b) => a + b, 0) / c.mean_pnl.length).toFixed(1) : '…'; },
    b256_paper: () => { const a = DATA.ablation.b256_cvar99_30k_constlr; return a ? a.running.mean.toFixed(2) : '…'; },
    b_formula_pts: () => (DATA.bates ? Math.round(Math.abs(DATA.bates.edge['mv_delta|bs_delta'].pct[0])) : '…'),
    edge_all: () => rng([...DATA.heston.edge['deep_prev_true|best_rule'].pct, ...(DATA.bates ? DATA.bates.edge['deep_prev_true|best_rule'].pct : [])].map(Math.abs), 1, false),
    real_scratch_abs: () => rng(DATA.btc.windows.kumar.groups.scratch.filter(r => r.key !== 'band').map(r => r.pct), 0, false),
    bias_slope: () => { const b = DATA.btc.bias; if (!b) return '…'; const sx = b.points.reduce((a, q) => a + q.absdev * q.absdev, 0), sxy = b.points.reduce((a, q) => a + q.absdev * q.pct, 0); return (sxy / sx / 100).toFixed(0); },
    y21_tilt: () => { const b = DATA.btc.bias; return b ? b.y2021.ffn_noprev.signed.toFixed(2) : '…'; },
    y21_pnl: () => { const b = DATA.btc.bias; return b ? Math.round(b.y2021.ffn_noprev.mean_pnl) : '…'; },
    y21_delta_pnl: () => 28,
    real_scratch: () => rng(DATA.btc.windows.kumar.groups.scratch.filter(r => r.key !== 'band').map(r => r.pct)),
};
function applyBindings(root = document) {
    $$('[data-bind]', root).forEach(el => { let v = DATA; for (const k of el.dataset.bind.split('.')) v = v == null ? v : v[k]; el.textContent = v == null ? '…' : (typeof v === 'number' ? (el.dataset.d === '0' ? Math.round(v).toLocaleString('en-US') : v.toFixed(parseInt(el.dataset.d || '2', 10))) : v); });
    $$('[data-calc]', root).forEach(el => { try { el.textContent = CALC[el.dataset.calc](); } catch (e) { el.textContent = '…'; } });
}

/* ---------- scoreboard note and backup tables ---------- */
function td(tr, html, cls) { const c = document.createElement('td'); if (cls) c.className = cls; c.innerHTML = html; tr.appendChild(c); return c; }
const BI = (zh, en) => `<span lang="zh">${zh}</span><span lang="en">${en}</span>`;
function buildTables() {
    const ab = DATA.ablation, r3 = $('#score-r3');
    const b256 = ab.b256_cvar99_30k_constlr || ab.b256_cvar99_30k || ab.b256_cvar99_8k;
    if (r3) r3.innerHTML = b256 ? BI(`尾部更薄；照论文的设置训练是 ${b256.running.mean.toFixed(2)}`, `thinner tail; trained as in the paper we get ${b256.running.mean.toFixed(2)}`) : BI('我们的尾部更薄', 'our tail is thinner');
    const c = ab.b256_cvar99_30k_constlr, dcy = ab.b256_cvar99_30k, ours = ab.b4096_cvar99;
    if (c && dcy) {
        const gap = 3.49 - ours.test.mean, got = c.running.mean - ours.test.mean;
        const zh = `按论文的设置（batch 256、学习率不衰减）训练，照默认方式用滑动平均评估，我们得到 ${c.running.mean.toFixed(2)}；重新估计统计量后是 ${c.recal.mean.toFixed(2)}，让学习率衰减是 ${dcy.recal.mean.toFixed(2)}。所以 ${gap.toFixed(2)} 的差距里大约 ${got.toFixed(1)} 来自优化上的细节，剩下的我们解释不了。`;
        const en = `Trained as in the paper (batch 256, constant learning rate) and evaluated the default way with running averages we get ${c.running.mean.toFixed(2)}; ${c.recal.mean.toFixed(2)} after re-estimation and ${dcy.recal.mean.toFixed(2)} with a decaying learning rate. So about ${got.toFixed(1)} of the ${gap.toFixed(2)} gap is optimisation detail; the rest we cannot explain.`;
        [['note-r3-zh', zh], ['note-batch-zh', zh], ['note-r3-en', en], ['note-batch-en', en]].forEach(([id, t]) => { const el = document.getElementById(id); if (el) el.textContent = t; });
    }
    /* batch-size table */
    const tb = $('#batch-table tbody'); if (tb) {
        tb.innerHTML = '';
        const rows = [['b4096_cvar99', 'batch 4096，8000 步（我们的做法）', 'batch 4096, 8,000 steps (our recipe)'], ['b256_cvar99_8k', 'batch 256，8000 步', 'batch 256, 8,000 steps'], ['b256_cvar99_30k', 'batch 256，30000 步，学习率衰减', 'batch 256, 30,000 steps, decaying learning rate'], ['b256_cvar99_30k_constlr', 'batch 256，30000 步，学习率不衰减（论文的设置）', 'batch 256, 30,000 steps, constant learning rate (the paper’s setting)']];
        rows.forEach(([k, zh, en]) => { const a = ab[k]; if (!a) return; const tr = document.createElement('tr'); td(tr, BI(zh, en)); td(tr, `${a.running.mean.toFixed(2)} <span class="small">(${a.running.min.toFixed(2)}–${a.running.max.toFixed(2)})</span>`, 'n'); td(tr, `${a.recal.mean.toFixed(2)} <span class="small">± ${a.recal.sd.toFixed(2)}</span>`, 'n'); tb.appendChild(tr); });
        const tr = document.createElement('tr'); td(tr, BI('论文报告', 'reported in the paper')); td(tr, '3.49', 'n c-ref'); td(tr, '–', 'n c-ref'); tb.appendChild(tr);
        const m = ab.b4096_cvar99.model; $('#batch-note').innerHTML = BI(`括号里是各随机种子的最小和最大值。模型对冲在同一指标下是 ${m.mean.toFixed(2)}：网络可以照搬模型对冲，所以训练到位的网络不应高于它。`, `Brackets: minimum and maximum over seeds. The model hedge scores ${m.mean.toFixed(2)} on the same metric; a network can copy the model hedge, so a converged network should not exceed it.`);
    }
    /* four-window table */
    const wt = $('#windows-table'); if (wt) {
        const W = DATA.btc.windows, cols = [['kumar', 'Kumar 窗口', 'Kumar window'], ['ext', '2025–26（未碰过）', '2025–26 (untouched)'], ['rolling', '2024 滚动', '2024 rolling'], ['y2021', '2021', '2021']];
        wt.tHead.innerHTML = '<tr><th style="width:27%"></th>' + cols.map(c => `<th>${BI(c[1], c[2])}<br><span style="letter-spacing:0;text-transform:none">${W[c[0]].days} ${BI('天', 'days')} · delta ${Math.round(W[c[0]].delta_cvar)} USD</span></th>`).join('') + '</tr>';
        const body = wt.tBodies[0]; body.innerHTML = '';
        VIZ['s-real'].GROUPS.forEach(([g, z1, z2, e1, e2]) => {
            const head = document.createElement('tr'); const c = td(head, BI(z1 + (z2 ? ' ' + z2 : ''), e1 + (e2 ? ' ' + e2 : '')), g === 'rule' ? 'c-rule' : 'c-net'); c.colSpan = 5; c.style.cssText = 'font-family:var(--font-mono);font-size:19px;padding:8px 16px 2px;letter-spacing:.06em;border-bottom:none'; body.appendChild(head);
            const keys = (W.kumar.groups[g] || []).map(r => r.key).filter(k => g !== 'rule' || k === 'ww(lam=60)');
            keys.forEach(k => { const tr = document.createElement('tr'); const lab = W.kumar.groups[g].find(r => r.key === k); td(tr, BI(lab.zh, lab.en));
                cols.forEach(cw => { const r = ((W[cw[0]].groups[g]) || []).find(q => q.key === k); td(tr, r ? `<span style="color:var(${r.lo > 0 ? '--loss' : r.hi < 0 ? '--ok' : '--ink'})">${signed(r.pct)}</span> <span class="small" style="font-size:18px">[${signed(r.lo, 0)}, ${signed(r.hi, 0)}]</span>` : '<span class="c-muted">–</span>', 'n'); });
                body.appendChild(tr); });
        });
    }
    /* benchmark table */
    const bt = $('#bench-table'); if (bt) {
        bt.tHead.innerHTML = '<tr>' + [['成本', 'cost'], ['BS delta', 'BS delta'], ['BS 类最好', 'best BS-based'], ['最小方差 delta', 'min-variance delta'], ['公式类最好', 'best formula'], ['区间网络', 'band network'], ['网络（无持仓输入）', 'network (no position input)'], ['网络（有持仓输入）', 'network (position input)'], ['网络对最好的规则', 'network vs best rule']].map(c => `<th>${BI(c[0], c[1])}</th>`).join('') + '</tr>';
        const body = bt.tBodies[0]; body.innerHTML = '';
        [['heston', '不会跳的市场（Heston）', 'Market without jumps (Heston)'], ['bates', '会跳的市场（Bates）', 'Market with jumps (Bates)']].forEach(([wk, zh, en]) => {
            const D = DATA[wk]; if (!D) return; const head = document.createElement('tr'); const c = td(head, BI(zh, en), 'c-rule'); c.colSpan = 9; c.style.cssText = 'font-family:var(--font-mono);font-size:19px;padding:10px 16px 2px;border-bottom:none'; body.appendChild(head);
            D.costs.forEach((cst, i) => { const tr = document.createElement('tr'), R = D.rows, e = D.edge['deep_prev_true|best_rule'];
                td(tr, (cst * 100).toFixed(2).replace(/\.?0+$/, '') + '%', 'n'); [R.bs_delta.cvar95[i], D.best_bs[i], R.mv_delta.cvar95[i], D.best_mv[i], R.ntb.cvar95[i], R.deep_prev_false.cvar95[i], R.deep_prev_true.cvar95[i]].forEach((v, j) => td(tr, v.toFixed(2), 'n' + (j === 6 ? ' c-net' : j === 3 ? ' c-rule' : '')));
                td(tr, `${signed(e.pct[i])}% <span class="small" style="font-size:18px">[${signed(e.lo[i])}, ${signed(e.hi[i])}]</span>`, 'n c-net'); body.appendChild(tr); });
        });
    }
}

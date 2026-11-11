/* ===========================================
   DECK ENGINE
   Fixed 1920×1080 stage, slide + step navigation, speaker notes, language and
   theme switches, overview, timer.  Each slide may register a visual module in
   VIZ[slide.id] with optional hooks init(el) / enter(step) / step(k, prev) /
   leave() / redraw(); the engine calls them as the presenter advances.
   Keys:  → Space PgDn  next step     ← PgUp  previous step     ↑ ↓  previous/next slide
          N notes   L language   D skin   O overview   T timer   R replay   F fullscreen   H help
   URL:   #3.2 = slide 3, step 2;  ?lang=en  ?theme=paper  ?print=1 (final state, no chrome)
   =========================================== */
const VIZ = {};
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const PARAMS = new URLSearchParams(location.search);
const PRINT = PARAMS.has('print');
/* remembered choices; storage may be unavailable (private window, sandboxed frame) */
const store = { get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* ignore */ } } };

class Deck {
    constructor() {
        this.stage = $('#deckStage');
        this.slides = $$('.slide', this.stage);
        this.cur = 0; this.stepNo = 0; this.t0 = null; this.wheelLock = 0;
        this.slides.forEach((s, i) => { s.dataset.index = i; s._steps = parseInt(s.dataset.steps || '0', 10); });
        this.lang = PARAMS.get('lang') || store.get('deck-lang') || document.documentElement.dataset.lang || 'zh';
        this.theme = PARAMS.get('theme') || store.get('deck-skin') || 'ink';
        document.documentElement.dataset.lang = this.lang;
        document.documentElement.dataset.skin = this.theme;
        if (PRINT) document.documentElement.classList.add('printing');
        if (typeof applyBindings === 'function') { applyBindings(); buildTables(); }   // numbers from DATA, in the chosen language
        this.scale(); window.addEventListener('resize', () => this.scale());
        this.slides.forEach(s => { const v = VIZ[s.id]; if (v && v.init) { try { v.init(s, this); } catch (e) { console.error('init', s.id, e); } } });
        this.buildOverview(); this.bindKeys(); this.bindPointer();
        const m = location.hash.match(/^#(\d+)(?:\.(\d+))?/);
        const start = PARAMS.has('slide') ? parseInt(PARAMS.get('slide'), 10) : (m ? parseInt(m[1], 10) : 0);
        const st = PRINT ? (PARAMS.has('step') ? parseInt(PARAMS.get('step'), 10) : 99) : (m && m[2] ? parseInt(m[2], 10) : 0);
        this.go(start, st, true);
        window.addEventListener('hashchange', () => { const h = location.hash.match(/^#(\d+)(?:\.(\d+))?/); if (h && (+h[1] !== this.cur)) this.go(+h[1], h[2] ? +h[2] : 0); });
        setTimeout(() => { const h = $('.hint'); if (h) h.classList.add('hide'); }, 6000);
        setInterval(() => this.tick(), 500);
    }

    /* ---- stage scaling: one transform, never reflow ---- */
    scale() {
        const f = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
        const x = (window.innerWidth - 1920 * f) / 2, y = (window.innerHeight - 1080 * f) / 2;
        this.stage.style.transform = `translate(${x}px, ${y}px) scale(${f})`;
    }

    /* ---- navigation ---- */
    go(i, step = 0, first = false) {
        i = Math.max(0, Math.min(i, this.slides.length - 1));
        const prev = this.slides[this.cur], next = this.slides[i];
        step = Math.max(0, Math.min(step, next._steps));
        if (!first && prev !== next) { const pv = VIZ[prev.id]; if (pv && pv.leave) pv.leave(); }
        this.slides.forEach((s, k) => { s.classList.toggle('active', k === i); s.classList.toggle('visible', k === i); });
        const changed = first || prev !== next;
        this.cur = i; const before = changed ? -1 : this.stepNo; this.stepNo = step;
        this.applyStep(next, step);
        const v = VIZ[next.id];
        if (v) { try { if (changed && v.enter) v.enter(step); if (v.step) v.step(step, before); } catch (e) { console.error('viz', next.id, e); } }
        this.chrome();
    }
    applyStep(slide, step) {
        $$('[data-at]', slide).forEach(el => {
            const at = +el.dataset.at, until = el.dataset.until ? +el.dataset.until : 1e9;
            el.classList.toggle('on', step >= at && step < until);
            el.classList.toggle('gone', step >= until);
        });
        slide.dataset.step = step;
    }
    next() {
        if (this.t0 === null) this.t0 = Date.now();
        const s = this.slides[this.cur];
        if (this.stepNo < s._steps) this.go(this.cur, this.stepNo + 1); else if (this.cur < this.slides.length - 1) this.go(this.cur + 1, 0);
    }
    prev() {
        if (this.stepNo > 0) this.go(this.cur, this.stepNo - 1);
        else if (this.cur > 0) this.go(this.cur - 1, this.slides[this.cur - 1]._steps);
    }
    replay() { const s = this.slides[this.cur], v = VIZ[s.id]; if (v && v.leave) v.leave(); if (v && v.enter) v.enter(this.stepNo); if (v && v.step) v.step(this.stepNo, this.stepNo - 1); }

    /* ---- chrome: progress, counter, notes, hash ---- */
    chrome() {
        const main = this.slides.filter(s => !s.classList.contains('backup')).length;
        const s = this.slides[this.cur], isBackup = s.classList.contains('backup');
        $('.progress').style.width = (100 * Math.min(this.cur, main - 1) / (main - 1)) + '%';
        $('.counter').textContent = (isBackup ? 'B' + (this.cur - main + 1) : String(this.cur).padStart(2, '0') + ' / ' + String(main - 1).padStart(2, '0')) + (s._steps ? '  ·  ' + this.stepNo + '/' + s._steps : '');
        if (!PRINT) { try { history.replaceState(null, '', '#' + this.cur + (this.stepNo ? '.' + this.stepNo : '')); } catch (e) { /* sandboxed frame */ } }
        this.renderNotes();
        $$('.overview button').forEach((b, k) => b.classList.toggle('cur', k === this.cur));
    }
    renderNotes() {
        const s = this.slides[this.cur], box = $('.notes-drawer .body');
        const src = $(`.notes [lang="${this.lang}"]`, s) || $('.notes', s);
        box.innerHTML = src ? src.innerHTML : '<p>—</p>';
        $$('p[data-s]', box).forEach(p => p.classList.toggle('cur', +p.dataset.s === this.stepNo));
        const cur = $('p.cur', box); if (cur && $('.notes-drawer').classList.contains('show')) cur.scrollIntoView({ block: 'nearest' });
    }
    tick() {
        const el = $('.timer'); if (this.t0 === null) { el.textContent = '00:00'; return; }
        const sec = Math.floor((Date.now() - this.t0) / 1000);
        el.textContent = String(Math.floor(sec / 60)).padStart(2, '0') + ':' + String(sec % 60).padStart(2, '0');
        el.classList.toggle('warn', sec >= 390 && sec < 420); el.classList.toggle('over', sec >= 420);
    }
    setLang(l) { this.lang = l; document.documentElement.dataset.lang = l; document.documentElement.lang = l; store.set('deck-lang', l); if (typeof applyBindings === 'function') { applyBindings(); buildTables(); } this.redrawAll(); this.buildOverview(); this.chrome(); }
    setTheme(t) { this.theme = t; document.documentElement.dataset.skin = t; store.set('deck-skin', t); this.redrawAll(); }
    redrawAll() { this.slides.forEach(s => { const v = VIZ[s.id]; if (v && v.redraw) { try { v.redraw(s === this.slides[this.cur] ? this.stepNo : null); } catch (e) { console.error(e); } } }); }

    buildOverview() {
        const grid = $('.overview .grid'), grid2 = $('.overview .grid2'); grid.innerHTML = ''; grid2.innerHTML = '';
        this.slides.forEach((s, i) => {
            const b = document.createElement('button');
            const t = $(`h1 [lang="${this.lang}"], h2 [lang="${this.lang}"]`, s) || $('h1, h2', s);
            const backup = s.classList.contains('backup');
            b.innerHTML = `<b>${backup ? 'BACKUP' : String(i).padStart(2, '0')}</b>${t ? t.textContent.trim().slice(0, 60) : s.id}`;
            b.onclick = () => { $('.overview').classList.remove('show'); this.go(i, 0); };
            (backup ? grid2 : grid).appendChild(b);
        });
    }

    bindKeys() {
        document.addEventListener('keydown', e => {
            if (e.target && e.target.isContentEditable) return;
            if (e.metaKey || e.ctrlKey || e.altKey) return;
            const k = e.key;
            if (k === 'ArrowRight' || k === ' ' || k === 'PageDown' || k === 'Enter') { e.preventDefault(); this.next(); }
            else if (k === 'ArrowLeft' || k === 'PageUp' || k === 'Backspace') { e.preventDefault(); this.prev(); }
            else if (k === 'ArrowDown') { e.preventDefault(); this.go(this.cur + 1, 0); }
            else if (k === 'ArrowUp') { e.preventDefault(); this.go(this.cur - 1, 0); }
            else if (k === 'Home') this.go(0, 0);
            else if (k === 'End') this.go(this.slides.filter(s => !s.classList.contains('backup')).length - 1, 0);
            else if (k === 'n' || k === 'N') { $('.notes-drawer').classList.toggle('show'); this.renderNotes(); }
            else if (k === 'l' || k === 'L') this.setLang(this.lang === 'zh' ? 'en' : 'zh');
            else if (k === 'd' || k === 'D') this.setTheme(this.theme === 'ink' ? 'paper' : 'ink');
            else if (k === 'o' || k === 'O' || k === 'g' || k === 'G') $('.overview').classList.toggle('show');
            else if (k === 't' || k === 'T') { $('.timer').classList.toggle('show'); if (e.shiftKey) this.t0 = null; }
            else if (k === 'r' || k === 'R') this.replay();
            else if (k === 'f' || k === 'F') { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {}); }
            else if (k === 'h' || k === 'H' || k === '?') $('.help').classList.toggle('show');
            else if (k === 'Escape') { $('.overview').classList.remove('show'); $('.help').classList.remove('show'); }
        });
    }
    bindPointer() {
        const vp = $('.deck-viewport');
        vp.addEventListener('click', e => {
            if (document.body.classList.contains('editing')) return;
            if (e.target.closest('button, a, input, [data-noadvance]')) return;
            if (e.clientX < window.innerWidth * 0.16) this.prev(); else this.next();
        });
        let x0 = null;
        vp.addEventListener('touchstart', e => { x0 = e.touches[0].clientX; }, { passive: true });
        vp.addEventListener('touchend', e => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 50) { dx < 0 ? this.next() : this.prev(); } x0 = null; }, { passive: true });
        window.addEventListener('wheel', e => {
            if ($('.overview').classList.contains('show') || e.target.closest('.notes-drawer')) return;
            const now = Date.now(); if (now < this.wheelLock || Math.abs(e.deltaY) < 30) return;
            this.wheelLock = now + 650; e.deltaY > 0 ? this.next() : this.prev();
        }, { passive: true });
    }
}

/* ===========================================
   SHARED DRAWING HELPERS
   =========================================== */
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const L = (zh, en) => (document.documentElement.dataset.lang === 'en' ? en : zh);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;
const easeOut = t => 1 - Math.pow(1 - t, 3);
const easeInOut = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const fmt = (x, d = 2) => (x === null || x === undefined || isNaN(x) ? '–' : Number(x).toFixed(d));
const signed = (x, d = 1) => { const t = Math.abs(x).toFixed(d); return (parseFloat(t) === 0 ? '' : x > 0 ? '+' : '−') + t; };   // never '+0' or '−0'

/* A cancellable animation scope per slide: tweens started through it stop when the slide is left. */
class Anim {
    constructor() { this.alive = new Set(); }
    tween(ms, fn, done, ease = easeInOut) {
        if (PRINT || matchMedia('(prefers-reduced-motion: reduce)').matches) { fn(1); if (done) done(); return { cancel() {} }; }
        const h = { stop: false }; const t0 = performance.now();
        const loop = now => {
            if (h.stop) return;
            const t = clamp((now - t0) / ms, 0, 1); fn(ease(t), t);
            if (t < 1) requestAnimationFrame(loop); else { this.alive.delete(h); if (done) done(); }
        };
        this.alive.add(h); requestAnimationFrame(loop);
        return { cancel: () => { h.stop = true; this.alive.delete(h); } };
    }
    loop(fn) {
        if (PRINT) { fn(0, 0); return { cancel() {} }; }
        const h = { stop: false }; const t0 = performance.now(); let last = t0;
        const f = now => { if (h.stop) return; fn((now - t0) / 1000, (now - last) / 1000); last = now; requestAnimationFrame(f); };
        this.alive.add(h); requestAnimationFrame(f);
        return { cancel: () => { h.stop = true; this.alive.delete(h); } };
    }
    later(ms, fn) { if (PRINT) { fn(); return; } const h = { stop: false }; this.alive.add(h); setTimeout(() => { if (!h.stop) { this.alive.delete(h); fn(); } }, ms); }
    stop() { this.alive.forEach(h => { h.stop = true; }); this.alive.clear(); }
}

/* Canvas sized in stage pixels, backed by device pixels (the stage transform does the rest). */
function makeCanvas(host) {
    const c = document.createElement('canvas'); host.appendChild(c);
    const w = host.clientWidth || parseFloat(host.style.width), h = host.clientHeight || parseFloat(host.style.height);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    const g = c.getContext('2d'); g.scale(dpr, dpr);
    return { c, g, w, h };
}
const NS = 'http://www.w3.org/2000/svg';
function svgEl(tag, attrs = {}, parent = null, text = null) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
}
function makeSvg(host) {
    host.querySelectorAll('svg').forEach(s => s.remove());
    const w = host.clientWidth || parseFloat(host.style.width), h = host.clientHeight || parseFloat(host.style.height);
    const s = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, width: w, height: h }, host);
    return { s, w, h };
}
const scaleLin = (d0, d1, r0, r1) => x => r0 + (x - d0) / (d1 - d0) * (r1 - r0);

/* Count a number up inside an element. */
function countTo(anim, el, from, to, ms = 900, d = 2, prefix = '', suffix = '') {
    anim.tween(ms, t => { el.textContent = prefix + fmt(lerp(from, to, t), d) + suffix; }, null, easeOut);
}

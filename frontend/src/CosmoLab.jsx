import { useState, useCallback, useRef, useEffect } from "react";

const COLORS = ["#38bdf8","#f472b6","#a78bfa","#34d399","#fb923c","#facc15"];
const GLOW   = ["rgba(56,189,248,","rgba(244,114,182,","rgba(167,139,250,","rgba(52,211,153,","rgba(251,146,60,","rgba(250,204,21,"];
const BANDS  = ["u","g","r","i","z"];

// ─── Metric Card ─────────────────────────────────────────────────────────────
function MetricCard({ label, value, unit = "", sub, accent = "#38bdf8", icon }) {
  return (
    <div style={{ borderColor: accent + "25", background: "rgba(4,9,26,.9)" }}
         className="rounded-xl border p-3 flex flex-col gap-1">
      <div className="text-[9px] font-mono uppercase tracking-[1.5px] font-bold" style={{ color: accent }}>
        {icon} {label}
      </div>
      <div className="text-[19px] font-bold text-white leading-none tabular-nums">
        {value !== null && value !== undefined
          ? `${typeof value === "number" ? value.toLocaleString("es", { maximumFractionDigits: 4 }) : value}${unit}`
          : <span className="text-slate-700 text-sm">—</span>}
      </div>
      {sub && <div className="text-[9px] text-slate-600">{sub}</div>}
    </div>
  );
}

// ─── Tooltip holográfico con firma espectral ──────────────────────────────────
function SpectralTooltip({ point, raw, label, prob, color }) {
  if (!point) return null;
  const vals = [raw.u, raw.g, raw.r, raw.i, raw.z];
  const bmin = Math.min(...vals), bmax = Math.max(...vals);
  return (
    <div style={{ borderColor: color + "80", background: "rgba(2,6,23,.97)", minWidth: 210 }}
         className="rounded-xl border p-3 text-[10px] font-mono shadow-2xl pointer-events-none">
      <div className="flex items-center gap-1.5 font-bold text-[12px] mb-2">
        <span style={{ background: color }} className="w-[7px] h-[7px] rounded-full" />
        Clúster {label}
        {prob !== null && (
          <span className="ml-auto text-slate-500 text-[9px]">P={Math.round(prob * 100)}%</span>
        )}
      </div>
      <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 text-[9px] mb-2">
        <span className="text-slate-600">PC1</span><span className="text-slate-300">{point.pc1.toFixed(3)}</span>
        <span className="text-slate-600">PC2</span><span className="text-slate-300">{point.pc2.toFixed(3)}</span>
        <span className="text-slate-600">redshift</span><span style={{ color: "#facc15" }}>{raw.redshift.toFixed(4)}</span>
      </div>
      <div className="border-t border-slate-800 pt-2 mt-1">
        <div className="text-[8px] text-slate-600 uppercase tracking-widest mb-1.5">Firma espectral ugriz</div>
        {BANDS.map((b, bi) => {
          const v = vals[bi];
          const pct = ((v - bmin) / (bmax - bmin || 1) * 100).toFixed(1);
          return (
            <div key={b} className="flex items-center gap-1.5 mb-0.5">
              <span className="text-slate-600 text-[9px] w-2.5 text-right">{b}</span>
              <div className="flex-1 h-[5px] rounded-full" style={{ background: "#0f172a" }}>
                <div style={{ width: `${pct}%`, background: color }} className="h-[5px] rounded-full" />
              </div>
              <span className="text-slate-500 text-[9px] w-8 text-right">{v.toFixed(2)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ─── Canvas Scatter (con glow, densidad, zoom/pan, animación) ─────────────────
function CosmicCanvas({ result, algorithm, nClusters, glowOn, densityOn }) {
  const canvasRef = useRef(null);
  const wrapRef   = useRef(null);
  const viewRef   = useRef({ scale: 1, ox: 0, oy: 0 });
  const dragRef   = useRef({ on: false, sx: 0, sy: 0, ox0: 0, oy0: 0 });
  const animRef   = useRef({ from: null, start: 0, dur: 700, running: false });
  const boundsRef = useRef({ pc1min: 0, pc1max: 1, pc2min: 0, pc2max: 1, W: 600, H: 300 });
  const hovRef    = useRef(-1);
  const [tooltip, setTooltip] = useState(null); // { x, y, idx }
  const PAD = 44;

  const computeBounds = useCallback((pts, W, H) => {
    const pc1min = Math.min(...pts.map(p => p.pc1));
    const pc1max = Math.max(...pts.map(p => p.pc1));
    const pc2min = Math.min(...pts.map(p => p.pc2));
    const pc2max = Math.max(...pts.map(p => p.pc2));
    boundsRef.current = { pc1min, pc1max, pc2min, pc2max, W, H };
  }, []);

  const toSX = useCallback((v) => {
    const { pc1min, pc1max, W } = boundsRef.current;
    return ((v - pc1min) / (pc1max - pc1min)) * (W - PAD * 2) + PAD;
  }, []);
  const toSY = useCallback((v) => {
    const { pc2min, pc2max, H } = boundsRef.current;
    return (1 - (v - pc2min) / (pc2max - pc2min)) * (H - PAD * 2) + PAD;
  }, []);

  const ease = (t) => t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;

  const drawFrame = useCallback((ctx, t = 1) => {
    if (!result) return;
    const { pts, labels, probs, centers, raw } = result;
    const { W, H } = boundsRef.current;
    const view = viewRef.current;
    const anim = animRef.current;
    ctx.clearRect(0, 0, W, H);

    ctx.save();
    ctx.translate(view.ox, view.oy);
    ctx.scale(view.scale, view.scale);

    // grid axes
    ctx.strokeStyle = "rgba(255,255,255,0.03)";
    ctx.lineWidth = 1 / view.scale;
    const x0 = toSX(0), y0 = toSY(0);
    ctx.beginPath(); ctx.moveTo(x0, PAD); ctx.lineTo(x0, H - PAD); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(PAD, y0); ctx.lineTo(W - PAD, y0); ctx.stroke();

    // density overlay
    if (densityOn) {
      const cW = 32, cH = 32;
      const cols = Math.ceil(W / cW), rows = Math.ceil(H / cH);
      const grid = new Array(cols * rows).fill(0);
      pts.forEach((p, i) => {
        const sx = anim.from && t < 1
          ? anim.from[i].sx + (toSX(p.pc1) - anim.from[i].sx) * ease(t)
          : toSX(p.pc1);
        const sy = anim.from && t < 1
          ? anim.from[i].sy + (toSY(p.pc2) - anim.from[i].sy) * ease(t)
          : toSY(p.pc2);
        const ci = Math.floor(sx / cW), ri = Math.floor(sy / cH);
        if (ci >= 0 && ci < cols && ri >= 0 && ri < rows) grid[ri * cols + ci]++;
      });
      const maxD = Math.max(...grid, 1);
      for (let ri = 0; ri < rows; ri++) for (let ci = 0; ci < cols; ci++) {
        const d = grid[ri * cols + ci];
        if (!d) continue;
        const alpha = Math.min(d / maxD * 0.22, 0.16);
        ctx.fillStyle = `rgba(56,189,248,${alpha.toFixed(3)})`;
        ctx.fillRect(ci * cW, ri * cH, cW, cH);
      }
    }

    const clusterCounts = Array(nClusters).fill(0);
    pts.forEach((_, i) => clusterCounts[labels[i]]++);
    const maxCount = Math.max(...clusterCounts, 1);

    // points
    pts.forEach((p, i) => {
      const cl = labels[i] % COLORS.length;
      const c = COLORS[cl], gc = GLOW[cl];
      const prob = probs ? probs[i] : null;
      const alpha = prob !== null ? (0.3 + prob * 0.65)
                  : densityOn ? (0.25 + clusterCounts[labels[i]] / maxCount * 0.55) : 0.75;
      const sz = prob !== null ? (2 + prob * 4.5)
               : densityOn ? (2.2 + clusterCounts[labels[i]] / maxCount * 2) : 3.5;
      const isHov = hovRef.current === i;
      const et = ease(t);

      const sx = anim.from && t < 1
        ? anim.from[i].sx + (toSX(p.pc1) - anim.from[i].sx) * et
        : toSX(p.pc1);
      const sy = anim.from && t < 1
        ? anim.from[i].sy + (toSY(p.pc2) - anim.from[i].sy) * et
        : toSY(p.pc2);

      // glow halo
      if (glowOn) {
        const glowAlpha = isHov ? 0.55 : (prob !== null ? prob * 0.32 : 0.22);
        const glowR = isHov ? sz * 5.5 : sz * 3.8;
        const grd = ctx.createRadialGradient(sx, sy, 0, sx, sy, glowR);
        grd.addColorStop(0, gc + Math.min(glowAlpha, 0.7).toFixed(2) + ")");
        grd.addColorStop(1, gc + "0)");
        ctx.fillStyle = grd;
        ctx.beginPath(); ctx.arc(sx, sy, glowR, 0, Math.PI * 2); ctx.fill();
      }

      // core dot
      ctx.globalAlpha = isHov ? 1 : alpha;
      ctx.fillStyle = c;
      ctx.beginPath(); ctx.arc(sx, sy, isHov ? sz * 1.7 : sz, 0, Math.PI * 2); ctx.fill();

      if (isHov) {
        ctx.strokeStyle = c; ctx.lineWidth = 1.5 / view.scale; ctx.globalAlpha = 0.7;
        ctx.beginPath(); ctx.arc(sx, sy, sz * 2.8, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    });

    // K-Means centers
    if (centers && algorithm === "kmeans") {
      centers.forEach((c) => {
        const cx = toSX(c.pc1), cy = toSY(c.pc2);
        if (glowOn) {
          const grd = ctx.createRadialGradient(cx, cy, 0, cx, cy, 20);
          grd.addColorStop(0, "rgba(255,255,255,0.3)");
          grd.addColorStop(1, "rgba(255,255,255,0)");
          ctx.fillStyle = grd;
          ctx.beginPath(); ctx.arc(cx, cy, 20, 0, Math.PI * 2); ctx.fill();
        }
        ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 2 / view.scale;
        ctx.beginPath(); ctx.moveTo(cx - 9, cy); ctx.lineTo(cx + 9, cy); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(cx, cy - 9); ctx.lineTo(cx, cy + 9); ctx.stroke();
        ctx.fillStyle = "#fff"; ctx.globalAlpha = 0.95;
        ctx.beginPath(); ctx.arc(cx, cy, 3, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 1;
      });
    }

    ctx.restore();

    // axis labels
    ctx.fillStyle = "#1e293b"; ctx.font = "9px monospace"; ctx.textAlign = "center";
    ctx.fillText("PC1", W / 2, H - 5);
    ctx.save(); ctx.translate(10, H / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("PC2", 0, 0); ctx.restore();

    if (view.scale !== 1 || view.ox !== 0 || view.oy !== 0) {
      ctx.fillStyle = "rgba(56,189,248,.5)"; ctx.font = "8px monospace"; ctx.textAlign = "right";
      ctx.fillText(`zoom ×${view.scale.toFixed(1)}`, W - 8, H - 6);
    }
  }, [result, algorithm, nClusters, glowOn, densityOn, toSX, toSY]);

  // animate when result changes
  const prevPtsRef = useRef(null);
  useEffect(() => {
    if (!result || !canvasRef.current || !wrapRef.current) return;
    const wrap = wrapRef.current;
    const W = wrap.clientWidth;
    const H = Math.max(wrap.clientHeight - 10, 300);
    const cv = canvasRef.current;
    cv.width = W; cv.height = H;
    computeBounds(result.pts, W, H);

    const prevPts = prevPtsRef.current;
    if (prevPts && prevPts.length === result.pts.length) {
      animRef.current.from = prevPts.map(p => ({ sx: toSX(p.pc1), sy: toSY(p.pc2) }));
    } else {
      animRef.current.from = null;
    }
    animRef.current.start = performance.now();
    animRef.current.running = true;
    prevPtsRef.current = result.pts;

    const ctx = cv.getContext("2d");
    const step = (now) => {
      const t = Math.min((now - animRef.current.start) / animRef.current.dur, 1);
      drawFrame(ctx, t);
      if (t < 1) requestAnimationFrame(step);
      else animRef.current.running = false;
    };
    requestAnimationFrame(step);
  }, [result, computeBounds, drawFrame, toSX, toSY]);

  // redraw on effect toggles
  useEffect(() => {
    if (!result || !canvasRef.current) return;
    const ctx = canvasRef.current.getContext("2d");
    drawFrame(ctx, 1);
  }, [glowOn, densityOn, drawFrame, result]);

  // canvas events
  const handleMouseMove = useCallback((e) => {
    if (!result || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const view = viewRef.current;

    if (dragRef.current.on) {
      view.ox = dragRef.current.ox0 + (mx - dragRef.current.sx);
      view.oy = dragRef.current.oy0 + (my - dragRef.current.sy);
      const ctx = canvasRef.current.getContext("2d");
      drawFrame(ctx, 1);
      return;
    }

    const wx = (mx - view.ox) / view.scale, wy = (my - view.oy) / view.scale;
    let best = -1, bd = 400;
    result.pts.forEach((p, i) => {
      const d = (toSX(p.pc1) - wx) ** 2 + (toSY(p.pc2) - wy) ** 2;
      if (d < bd) { bd = d; best = i; }
    });

    if (best !== hovRef.current) {
      hovRef.current = best;
      const ctx = canvasRef.current.getContext("2d");
      drawFrame(ctx, 1);
    }
    setTooltip(best >= 0 ? { x: mx, y: my, idx: best } : null);
  }, [result, drawFrame, toSX, toSY]);

  const handleMouseLeave = useCallback(() => {
    hovRef.current = -1;
    dragRef.current.on = false;
    setTooltip(null);
    if (result && canvasRef.current) drawFrame(canvasRef.current.getContext("2d"), 1);
  }, [result, drawFrame]);

  const handleWheel = useCallback((e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.88;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const view = viewRef.current;
    const wx = (mx - view.ox) / view.scale, wy = (my - view.oy) / view.scale;
    view.scale = Math.max(0.3, Math.min(8, view.scale * factor));
    view.ox = mx - wx * view.scale;
    view.oy = my - wy * view.scale;
    if (result && canvasRef.current) drawFrame(canvasRef.current.getContext("2d"), 1);
  }, [result, drawFrame]);

  useEffect(() => {
    const cv = canvasRef.current;
    if (!cv) return;
    cv.addEventListener("wheel", handleWheel, { passive: false });
    return () => cv.removeEventListener("wheel", handleWheel);
  }, [handleWheel]);

  const zoomIn  = () => { viewRef.current.scale = Math.min(8, viewRef.current.scale * 1.3); if (result && canvasRef.current) drawFrame(canvasRef.current.getContext("2d"), 1); };
  const zoomOut = () => { viewRef.current.scale = Math.max(0.3, viewRef.current.scale * 0.77); if (result && canvasRef.current) drawFrame(canvasRef.current.getContext("2d"), 1); };
  const reset   = () => { viewRef.current = { scale: 1, ox: 0, oy: 0 }; if (result && canvasRef.current) drawFrame(canvasRef.current.getContext("2d"), 1); };

  const tip = tooltip && result ? {
    point: result.pts[tooltip.idx],
    raw:   result.raw[tooltip.idx],
    label: result.labels[tooltip.idx],
    prob:  result.probs ? result.probs[tooltip.idx] : null,
    color: COLORS[result.labels[tooltip.idx] % COLORS.length],
  } : null;

  return (
    <div ref={wrapRef} className="relative flex-1" style={{ minHeight: 300 }}>
      <canvas
        ref={canvasRef}
        style={{ display: result ? "block" : "none", cursor: "grab" }}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onMouseDown={(e) => {
          dragRef.current = { on: true, sx: e.nativeEvent.offsetX, sy: e.nativeEvent.offsetY, ox0: viewRef.current.ox, oy0: viewRef.current.oy };
          canvasRef.current.style.cursor = "grabbing";
        }}
        onMouseUp={() => { dragRef.current.on = false; canvasRef.current.style.cursor = "grab"; }}
      />

      {/* Zoom controls */}
      {result && (
        <div className="absolute bottom-2 right-2 flex gap-1">
          {[["+ Zoom", zoomIn], ["− Zoom", zoomOut], ["⟳", reset]].map(([lbl, fn]) => (
            <button key={lbl} onClick={fn}
              style={{ background: "rgba(2,6,23,.85)", border: "1px solid #0f172a", color: "#475569" }}
              className="text-[9px] px-2 py-1 rounded font-mono hover:border-sky-400 hover:text-sky-400 transition-colors">
              {lbl}
            </button>
          ))}
        </div>
      )}

      {/* Tooltip */}
      {tip && (
        <div className="absolute pointer-events-none z-20"
             style={{ left: tooltip.x + 14, top: Math.min(tooltip.y - 10, (wrapRef.current?.clientHeight ?? 400) - 200) }}>
          <SpectralTooltip {...tip} />
        </div>
      )}

      {!result && (
        <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-700 gap-3">
          <svg width="52" height="52" viewBox="0 0 52 52" fill="none" opacity=".3">
            <circle cx="26" cy="26" r="24" stroke="#38bdf8" strokeWidth="1" strokeDasharray="4 3"/>
            <circle cx="26" cy="26" r="9" stroke="#38bdf8" strokeWidth="1"/>
            <circle cx="26" cy="26" r="2.5" fill="#38bdf8" opacity=".5"/>
            {[[9,9],[43,12],[12,43],[41,40],[26,5]].map(([x,y],i) => (
              <circle key={i} cx={x} cy={y} r="1.4" fill="#38bdf8" opacity=".4"/>
            ))}
          </svg>
          <span className="text-xs font-mono text-slate-600">Configura parámetros y ejecuta el experimento</span>
        </div>
      )}
    </div>
  );
}

// ─── Main ─────────────────────────────────────────────────────────────────────
export default function CosmoLab() {
  const API = "http://localhost:8000";
  const [algo, setAlgo]       = useState("kmeans");
  const [k, setK]             = useState(3);
  const [cov, setCov]         = useState("full");
  const [glowOn, setGlowOn]   = useState(true);
  const [densOn, setDensOn]   = useState(true);
  const [result, setResult]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  // Transform API response to internal format
  const parseResult = (data) => ({
    pts:     data.points.map(p => ({ pc1: p.pc1, pc2: p.pc2 })),
    labels:  data.points.map(p => p.cluster),
    probs:   data.points[0].probability !== null ? data.points.map(p => p.probability) : null,
    centers: data.cluster_centers_pc,
    raw:     data.points.map(p => ({ u: p.u, g: p.g, r: p.r, i: p.i, z: p.z, redshift: p.redshift })),
    metrics: data.metrics,
  });

  const run = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      const res = await fetch(`${API}/api/process-ml`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ algorithm: algo, n_clusters: k, covariance_type: cov }),
      });
      if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
      setResult(parseResult(await res.json()));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [algo, k, cov]);

  const m = result?.metrics;

  return (
    <div className="min-h-screen flex flex-col bg-[#020617] text-slate-200 font-mono">

      {/* Header */}
      <header className="bg-[#04091a] border-b border-slate-900 px-5 py-2.5 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <svg width="26" height="26" viewBox="0 0 26 26" fill="none">
            <circle cx="13" cy="13" r="11" stroke="#38bdf8" strokeWidth="1" strokeDasharray="3 2"/>
            <circle cx="13" cy="13" r="4.5" stroke="#38bdf8" strokeWidth="1" fill="rgba(56,189,248,.1)"/>
            <circle cx="13" cy="13" r="1.8" fill="#38bdf8"/>
            {[[13,2,13,6.5],[13,19.5,13,24],[2,13,6.5,13],[19.5,13,24,13]].map(([x1,y1,x2,y2],i) => (
              <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#38bdf8" strokeWidth="1"/>
            ))}
          </svg>
          <div>
            <div className="text-sm font-bold text-slate-100 tracking-tight">CosmoLab <span className="text-[8px] text-blue-800 tracking-wider">v2</span></div>
            <div className="text-[8px] text-slate-700 tracking-[2px] uppercase">SDSS Unsupervised ML · Stellar Edition</div>
          </div>
        </div>
        <div className="flex gap-2 items-center text-[8px]">
          <span className="px-2 py-0.5 border border-slate-900 rounded text-slate-600">SDSS DR17</span>
          {m && <span className="px-2 py-0.5 border border-green-950 rounded text-green-400">● {m.n_samples} obj</span>}
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar */}
        <aside className="w-[210px] bg-[#03060f] border-r border-slate-900 p-3 flex flex-col gap-3 overflow-y-auto">

          <div>
            <div className="text-[9px] text-slate-700 uppercase tracking-[2px] font-bold mb-1.5">Algoritmo</div>
            <div className="grid grid-cols-2 gap-1">
              {[["kmeans","⬡ K-Means"],["gmm","◎ GMM"]].map(([id,lbl]) => (
                <button key={id} onClick={() => setAlgo(id)}
                  style={{ borderColor: algo===id ? "#38bdf8" : "#0f172a", color: algo===id ? "#38bdf8" : "#475569", background: algo===id ? "rgba(56,189,248,.08)" : "transparent" }}
                  className="py-1.5 rounded-lg border text-[11px] font-bold transition-all">
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="text-[9px] text-slate-700 uppercase tracking-[2px] font-bold mb-1.5">Clústeres (k = {k})</div>
            <input type="range" min={2} max={6} step={1} value={k} onChange={e => setK(+e.target.value)}
              className="w-full accent-sky-400 cursor-pointer"/>
            <div className="flex justify-between mt-1">
              {[2,3,4,5,6].map(v => (
                <span key={v} onClick={() => setK(v)} style={{ color: v===k ? "#38bdf8" : "#1e293b" }}
                  className="text-[9px] font-bold cursor-pointer">{v}</span>
              ))}
            </div>
          </div>

          {algo === "gmm" && (
            <div>
              <div className="text-[9px] text-slate-700 uppercase tracking-[2px] font-bold mb-1.5">Covarianza GMM</div>
              <select value={cov} onChange={e => setCov(e.target.value)}
                className="w-full bg-[#060d1f] border border-slate-900 text-slate-500 text-[10px] p-1.5 rounded-md font-mono cursor-pointer focus:outline-none focus:border-sky-400">
                {[["full","full — completa"],["tied","tied — compartida"],["diag","diag — diagonal"],["spherical","spherical — esférica"]].map(([v,l]) => (
                  <option key={v} value={v}>{l}</option>
                ))}
              </select>
            </div>
          )}

          <div>
            <div className="text-[9px] text-slate-700 uppercase tracking-[2px] font-bold mb-1.5">Efectos Visuales</div>
            {[["chk-glow","Glow estelar",glowOn,setGlowOn],["chk-dens","Densidad adaptativa",densOn,setDensOn]].map(([id,lbl,val,set]) => (
              <label key={id} className="flex items-center gap-1.5 text-[9px] text-slate-500 cursor-pointer mb-1">
                <input type="checkbox" checked={val} onChange={e => set(e.target.checked)} className="accent-sky-400"/>
                {lbl}
              </label>
            ))}
          </div>

          <div>
            <div className="text-[9px] text-slate-700 uppercase tracking-[2px] font-bold mb-1.5">Pipeline</div>
            {[["Carga SDSS","1200 obj"],["IQR Clip","k=2.5"],["StandardScaler",""],["PCA","2 comp."],
              [algo==="kmeans"?"K-Means++":"GaussianMixture",""],
              [algo==="kmeans"?"Silhouette":"BIC / AIC",""]].map(([name,detail],i) => (
              <div key={i} className="flex items-center gap-1.5 py-0.5">
                <div className="w-3.5 h-3.5 rounded-full flex items-center justify-center text-[8px] font-bold flex-shrink-0"
                     style={{ background: "rgba(56,189,248,.12)", color: "#38bdf8" }}>{i+1}</div>
                <span className="text-[9px] text-slate-400 font-bold">{name}</span>
                {detail && <span className="text-[8px] text-slate-700 ml-0.5">{detail}</span>}
              </div>
            ))}
          </div>

          <button onClick={run} disabled={loading}
            style={{ background: loading ? "rgba(56,189,248,.1)" : "#0ea5e9" }}
            className="mt-auto w-full py-2.5 rounded-lg border border-sky-500/30 text-white text-[11px] font-bold uppercase tracking-wider transition-colors hover:bg-sky-600 disabled:cursor-not-allowed">
            {loading ? "⟳ Procesando…" : "▶ Ejecutar Experimento"}
          </button>

          {error && (
            <div className="text-[10px] text-red-400 border border-red-950 rounded-lg p-2 bg-red-950/20">⚠ {error}</div>
          )}
        </aside>

        {/* Main */}
        <main className="flex-1 p-3 flex flex-col gap-3 overflow-y-auto">

          {m && (
            <div className="grid grid-cols-4 gap-2">
              <MetricCard label="Silhouette" value={m.silhouette_score !== null ? +m.silhouette_score.toFixed(4) : null} sub="cohesión intra-clúster" accent="#38bdf8" icon="◈"/>
              <MetricCard label="BIC" value={m.bic !== null ? Math.round(m.bic) : null} sub={m.aic !== null ? `AIC: ${Math.round(m.aic).toLocaleString()}` : "solo para GMM"} accent="#a78bfa" icon="◉"/>
              <MetricCard label="PCA Var." value={+m.pca_variance_cumulative.toFixed(1)} unit="%" sub={`PC1 ${m.pca_variance_pc1.toFixed(1)}% · PC2 ${m.pca_variance_pc2.toFixed(1)}%`} accent="#34d399" icon="◌"/>
              <MetricCard label="Tiempo" value={+m.execution_time_ms.toFixed(0)} unit=" ms" sub={`${m.n_samples} obj · k=${m.n_clusters}`} accent="#fb923c" icon="◷"/>
            </div>
          )}

          <div style={{ background: "rgba(2,6,18,.9)", borderColor: "#0f172a" }}
               className="flex-1 border rounded-xl p-3 flex flex-col" style={{ minHeight: 380 }}>
            <div className="flex items-start justify-between mb-2">
              <div>
                <div className="text-xs font-bold text-slate-100">Mapa Cósmico — Espacio PCA</div>
                <div className="text-[9px] text-slate-700 mt-0.5">
                  {result ? `${result.pts.length} objetos SDSS · ${algo.toUpperCase()} k=${k}` : "Ejecuta un experimento para visualizar los clústeres"}
                </div>
              </div>
              {result && (
                <div className="flex flex-wrap gap-2">
                  {Array.from({ length: k }, (_, i) => (
                    <div key={i} className="flex items-center gap-1 text-[9px] text-slate-500">
                      <span style={{ background: COLORS[i] }} className="w-2 h-2 rounded-full"/>
                      Clúster {i}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {loading ? (
              <div className="flex-1 flex flex-col items-center justify-center gap-3">
                <div className="w-9 h-9 border-2 border-sky-900 border-t-sky-400 rounded-full animate-spin"/>
                <span className="text-[10px] text-sky-400 tracking-[2px] uppercase">Procesando Pipeline…</span>
              </div>
            ) : (
              <CosmicCanvas result={result} algorithm={algo} nClusters={k} glowOn={glowOn} densityOn={densOn}/>
            )}
          </div>

          {m && (
            <div style={{ background: "rgba(8,30,55,.6)", borderColor: "#1e3a5f" }}
                 className="rounded-lg border px-3 py-2 text-[10px] text-sky-300">
              <span className="text-sky-600">ℹ</span>{" "}
              {algo === "kmeans" && m.silhouette_score !== null
                ? m.silhouette_score > 0.5
                  ? `✓ Silhouette ${m.silhouette_score.toFixed(3)}: clústeres bien separados y compactos.`
                  : m.silhouette_score > 0.25
                  ? `→ Silhouette ${m.silhouette_score.toFixed(3)}: estructura razonable con algo de solapamiento.`
                  : `⚠ Silhouette bajo (${m.silhouette_score.toFixed(3)}): considera cambiar k.`
                : `GMM BIC=${Math.round(m.bic).toLocaleString()} · AIC=${Math.round(m.aic).toLocaleString()} — menor valor indica mejor ajuste.`}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
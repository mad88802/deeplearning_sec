/* Interactive Dark-Theme HTML5 Canvas Charts */

window.Charts = (() => {
  const PALETTE = ["#06b6d4", "#10b981", "#8b5cf6", "#f59e0b", "#f43f5e", "#38bdf8", "#a78bfa"];

  function setupCanvas(canvas, heightPx) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(260, (canvas.parentElement?.clientWidth || 500) - 4);
    const height = heightPx || parseInt(canvas.getAttribute("height") || "220", 10);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawHorizontalBars(canvas, items) {
    if (!canvas || !items || !items.length) return;
    const { ctx, width, height } = setupCanvas(canvas, Math.max(200, items.length * 29 + 16));
    const maxVal = Math.max(...items.map((d) => d.count), 1);
    const padLeft = 105;
    const padRight = 85;
    const barArea = Math.max(70, width - padLeft - padRight);
    const rowH = (height - 12) / items.length;

    ctx.font = "12px Inter, Segoe UI, sans-serif";
    items.forEach((item, idx) => {
      const y = 8 + idx * rowH;
      const barH = Math.min(16, rowH - 8);
      const barW = (item.count / maxVal) * barArea;
      const color = item.label.toUpperCase() === "BENIGN" ? "#10b981" : PALETTE[(idx + 1) % PALETTE.length];

      ctx.fillStyle = "#cbd5e1";
      ctx.textAlign = "right";
      ctx.fillText(item.label.slice(0, 14), padLeft - 10, y + barH - 3);

      ctx.fillStyle = "rgba(255,255,255,0.05)";
      ctx.beginPath();
      ctx.roundRect(padLeft, y, barArea, barH, 4);
      ctx.fill();

      ctx.fillStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.roundRect(padLeft, y, Math.max(4, barW), barH, 4);
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "left";
      ctx.fillText(`${item.pct}%`, padLeft + barW + 8, y + barH - 3);
    });
  }

  function drawOriginDonut(canvas, slices, activeOrigin, onSelect) {
    if (!canvas || !slices || !slices.length) return;
    const { ctx, width, height } = setupCanvas(canvas, 200);
    const total = slices.reduce((s, a) => s + a.value, 0) || 1;
    const cx = Math.min(105, width * 0.28);
    const cy = height / 2;
    const r = Math.min(72, height * 0.38);
    const inner = r * 0.58;

    let ang = -Math.PI / 2;
    const hitRegions = [];

    slices.forEach((sl, idx) => {
      const sweep = (sl.value / total) * Math.PI * 2;
      const isSelected = activeOrigin === sl.key;
      const rr = isSelected ? r + 6 : r;

      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, rr, ang, ang + sweep);
      ctx.closePath();
      ctx.fillStyle = sl.color || PALETTE[idx % PALETTE.length];
      ctx.globalAlpha = activeOrigin === "all" || isSelected ? 0.92 : 0.35;
      ctx.fill();
      ctx.globalAlpha = 1;

      hitRegions.push({ start: ang, end: ang + sweep, key: sl.key });
      ang += sweep;
    });

    // Cutout center
    ctx.fillStyle = "#0e1524";
    ctx.beginPath();
    ctx.arc(cx, cy, inner, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#e6edf7";
    ctx.font = "bold 18px monospace";
    ctx.textAlign = "center";
    ctx.fillText(String(total), cx, cy + 2);
    ctx.fillStyle = "#8b9bb4";
    ctx.font = "10px Inter, sans-serif";
    ctx.fillText("FEATURES", cx, cy + 16);

    // Legend on right
    const lx = cx + r + 28;
    slices.forEach((sl, idx) => {
      const ly = 36 + idx * 34;
      ctx.fillStyle = sl.color || PALETTE[idx % PALETTE.length];
      ctx.beginPath();
      ctx.roundRect(lx, ly, 10, 10, 3);
      ctx.fill();

      ctx.fillStyle = activeOrigin === sl.key ? "#06b6d4" : "#e6edf7";
      ctx.font = "600 12px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`${sl.label} (${sl.value})`, lx + 18, ly + 9);
    });

    canvas.onclick = (ev) => {
      if (!onSelect) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const dx = mx - cx;
      const dy = my - cy;
      const dist = Math.hypot(dx, dy);
      if (dist >= inner && dist <= r + 10) {
        let a = Math.atan2(dy, dx);
        if (a < -Math.PI / 2) a += Math.PI * 2;
        const hit = hitRegions.find((h) => a >= h.start && a <= h.end);
        if (hit) onSelect(activeOrigin === hit.key ? "all" : hit.key);
      } else {
        // Legend click
        slices.forEach((sl, idx) => {
          const ly = 36 + idx * 34;
          if (mx >= lx && my >= ly - 6 && my <= ly + 18) {
            onSelect(activeOrigin === sl.key ? "all" : sl.key);
          }
        });
      }
    };
  }

  function drawSparkline(canvas, values) {
    if (!canvas) return;
    const { ctx, width, height } = setupCanvas(canvas, 92);
    const pts = values && values.length ? values : [0, 0];
    const maxV = Math.max(...pts, 5);
    const pad = 8;
    const w = width - pad * 2;
    const h = height - pad * 2;

    const grad = ctx.createLinearGradient(0, pad, 0, height);
    grad.addColorStop(0, "rgba(6, 182, 212, 0.35)");
    grad.addColorStop(1, "rgba(6, 182, 212, 0.0)");

    ctx.beginPath();
    pts.forEach((v, i) => {
      const x = pad + (pts.length === 1 ? w : (i / (pts.length - 1)) * w);
      const y = pad + h - (v / maxV) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#06b6d4";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.lineTo(pad + w, pad + h);
    ctx.lineTo(pad, pad + h);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
  }

  function drawCurves(canvas, history, metric = "loss") {
    if (!canvas || !history || !history.epoch || !history.epoch.length) return;
    const { ctx, width, height } = setupCanvas(canvas, 135);
    const pad = { l: 38, r: 10, t: 16, b: 22 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;

    const s1 = metric === "loss" ? history.train_loss : history.train_acc.map((v) => v * 100);
    const s2 = metric === "loss" ? history.val_loss : history.val_acc.map((v) => v * 100);
    const allVals = [...s1, ...s2];
    const minV = metric === "loss" ? 0 : Math.max(0, Math.floor(Math.min(...allVals) - 5));
    let maxV = metric === "loss" ? Math.max(...allVals, 0.2) * 1.1 : 100;
    if (maxV <= minV) maxV = minV + 1;

    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.font = "10px monospace";
    ctx.fillStyle = "#8b9bb4";
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (plotH * i) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(width - pad.r, y);
      ctx.stroke();
      const val = maxV - ((maxV - minV) * i) / 3;
      ctx.textAlign = "right";
      ctx.fillText(metric === "loss" ? val.toFixed(2) : `${val.toFixed(0)}%`, pad.l - 5, y + 3);
    }

    const drawSeries = (vals, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = pad.l + (vals.length === 1 ? plotW / 2 : (i / (vals.length - 1)) * plotW);
        const y = pad.t + ((maxV - v) / (maxV - minV)) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    drawSeries(s1, "#06b6d4");
    drawSeries(s2, "#10b981");

    ctx.textAlign = "left";
    ctx.fillStyle = "#06b6d4";
    ctx.fillText(`Train ${metric}`, pad.l + 4, 11);
    ctx.fillStyle = "#10b981";
    ctx.fillText(`Val ${metric}`, pad.l + 76, 11);
  }

  function drawTradeoffChart(canvas, results) {
    if (!canvas || !results || !results.length) return;
    const { ctx, width, height } = setupCanvas(canvas, 235);
    const pad = { l: 48, r: 22, t: 20, b: 34 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;

    const maxLat = Math.max(...results.map((r) => r.inference_ms), 0.1) * 1.15;
    const minF1 = Math.max(0, Math.min(...results.map((r) => r.f1_score)) - 8);
    const maxF1 = 100;

    ctx.strokeStyle = "rgba(148,163,184,0.14)";
    ctx.font = "10px monospace";
    ctx.fillStyle = "#8b9bb4";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(width - pad.r, y);
      ctx.stroke();
      const val = maxF1 - ((maxF1 - minF1) * i) / 4;
      ctx.textAlign = "right";
      ctx.fillText(`${val.toFixed(0)}%`, pad.l - 6, y + 3);
    }
    ctx.textAlign = "center";
    ctx.fillText("Latency (ms/sample) — lower is faster", pad.l + plotW / 2, height - 8);

    results.forEach((r) => {
      const x = pad.l + (r.inference_ms / maxLat) * plotW;
      const y = pad.t + ((maxF1 - r.f1_score) / Math.max(maxF1 - minF1, 1)) * plotH;
      const color = r.platform === "linux" ? "#06b6d4" : "#10b981";
      ctx.fillStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.fillStyle = "#e6edf7";
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = x > width - 110 ? "right" : "left";
      ctx.fillText(`${r.platform.toUpperCase()} ${r.model_name}`, x + (x > width - 110 ? -10 : 10), y + 4);
    });
  }

  function drawRocChart(canvas, results) {
    if (!canvas || !results || !results.length) return;
    const { ctx, width, height } = setupCanvas(canvas, 235);
    const pad = { l: 42, r: 16, t: 16, b: 30 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;

    ctx.strokeStyle = "rgba(148,163,184,0.25)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t + plotH);
    ctx.lineTo(pad.l + plotW, pad.t);
    ctx.stroke();
    ctx.setLineDash([]);

    results.forEach((r, idx) => {
      if (!r.roc_curve || !r.roc_curve.length) return;
      ctx.strokeStyle = PALETTE[idx % PALETTE.length];
      ctx.lineWidth = 2;
      ctx.beginPath();
      r.roc_curve.forEach((pt, i) => {
        const x = pad.l + pt.fpr * plotW;
        const y = pad.t + (1 - pt.tpr) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      ctx.fillStyle = PALETTE[idx % PALETTE.length];
      ctx.font = "10.5px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${r.platform.toUpperCase()} ${r.model_name} (${r.roc_auc}%)`, pad.l + 10, pad.t + 14 + idx * 14);
    });
  }

  return {
    drawHorizontalBars,
    drawOriginDonut,
    drawSparkline,
    drawCurves,
    drawTradeoffChart,
    drawRocChart,
  };
})();

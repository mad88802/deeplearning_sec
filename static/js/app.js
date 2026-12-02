/* NetGuard AI — Interactive Visual Controller (Tasks 1–6) */

(() => {
  const state = {
    task1: null,
    task2: null,
    task4: null,
    task5: null,
    task6: null,
    t1Origin: "all",
    t2Filter: "all",
    t3Timer: null,
    t5Timer: null,
    t3Spark: [],
    t6Sort: { key: "f1_score", dir: -1 },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showModal(title, html) {
    $("#modal-title").textContent = title;
    $("#modal-body").innerHTML = html;
    $("#modal-backdrop").classList.remove("hidden");
  }

  function hideModal() {
    $("#modal-backdrop").classList.add("hidden");
  }

  $("#modal-close").addEventListener("click", hideModal);
  $("#modal-backdrop").addEventListener("click", (e) => {
    if (e.target === $("#modal-backdrop")) hideModal();
  });

  // Tab Navigation
  $$(".nav-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      $$(".nav-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      $$(".tab-panel").forEach((p) => p.classList.remove("active"));
      $(`#tab-${tab}`).classList.add("active");

      if (tab === "task2" && !state.task2) loadTask2();
      if (tab === "task3") refreshTask3Status();
      if (tab === "task4" && !state.task4) loadTask4();
      if (tab === "task5") refreshTask5Status();
      if (tab === "task6") loadTask6();
    });
  });

  async function refreshOverview() {
    try {
      const ov = await API.get("/api/overview");
      $("#kpi-dataset").textContent = `${ov.dataset.rows.toLocaleString()}×${ov.dataset.cols}`;
      $("#kpi-feats").textContent = `${ov.features.linux}/${ov.features.pi}`;
      $("#kpi-scapy").textContent = ov.scapy.flows_logged.toLocaleString();
      $("#kpi-models").textContent = `${ov.models.trained}/6`;
      $("#sidebar-hw-label").textContent = ov.scapy.hardware;
      if (window.BG_STATE) {
        window.BG_STATE.boost = Boolean(ov.scapy.running || ov.models.training_running);
      }
    } catch (e) {
      console.error(e);
    }
  }

  // -------------------------------------------------------------------------
  // TASK 1: VISUAL DATASET EXPLORER
  // -------------------------------------------------------------------------
  async function loadTask1() {
    const data = await API.get("/api/task1");
    state.task1 = data;
    renderTask1(data);
    refreshOverview();
  }

  function renderTask1(data) {
    $("#t1-source-badge").textContent = data.source_name;
    $("#t1-shape-badge").textContent = `${data.shape.rows.toLocaleString()} × ${data.shape.cols}`;

    Charts.drawHorizontalBars($("#chart-class-dist"), data.class_distribution);
    drawTask1Donut();
    renderTask1Table();
  }

  function drawTask1Donut() {
    if (!state.task1) return;
    const counts = {};
    state.task1.features.forEach((f) => {
      counts[f.origin] = (counts[f.origin] || 0) + 1;
    });
    const slices = [
      { key: "Packet-level", label: "Packet", value: counts["Packet-level"] || 0, color: "#10b981" },
      { key: "Flow-level", label: "Flow", value: counts["Flow-level"] || 0, color: "#06b6d4" },
      { key: "Derived / Aggregated", label: "Derived", value: counts["Derived / Aggregated"] || 0, color: "#f59e0b" },
      { key: "Ground-Truth Annotation", label: "Target", value: counts["Ground-Truth Annotation"] || 0, color: "#8b5cf6" },
    ];
    const lbl = state.t1Origin === "all" ? `All (${state.task1.features.length})` : state.t1Origin;
    $("#t1-origin-active").textContent = lbl;

    Charts.drawOriginDonut($("#chart-origin-donut"), slices, state.t1Origin, (picked) => {
      state.t1Origin = picked;
      $("#t1-origin-filter").value = picked;
      drawTask1Donut();
      renderTask1Table();
    });
  }

  function renderTask1Table() {
    if (!state.task1) return;
    const q = $("#t1-search").value.trim().toLowerCase();
    const orig = $("#t1-origin-filter").value;
    state.t1Origin = orig;

    const rows = state.task1.features.filter((f) => {
      const okOrig = orig === "all" || f.origin === orig;
      const okQ = !q || f.name.toLowerCase().includes(q) || f.group.toLowerCase().includes(q);
      return okOrig && okQ;
    });

    $("#t1-feature-table tbody").innerHTML = rows
      .map((f, i) => {
        const st = f.stats || {};
        const origCls =
          f.origin === "Packet-level"
            ? "badge-emerald"
            : f.origin === "Flow-level"
            ? "badge-cyan"
            : f.origin === "Derived / Aggregated"
            ? "badge-amber"
            : "badge-violet";
        const dirty = (st.null_count || 0) + (st.inf_count || 0);
        const qual = !st.present
          ? `<span class="glow-badge badge-amber">Missing</span>`
          : dirty > 0
          ? `<span class="glow-badge badge-rose">Inf:${st.inf_count} NaN:${st.null_count}</span>`
          : `<span class="glow-badge badge-emerald">Clean</span>`;
        const range =
          f.name === "Label"
            ? `${st.unique_count || 0} classes`
            : st.present
            ? `${st.min ?? "—"} → ${st.max ?? "—"}`
            : "—";

        return `
          <tr data-fname="${esc(f.name)}">
            <td>${i + 1}</td>
            <td><strong>${esc(f.name)}</strong></td>
            <td><code>${esc(f.dtype.replace("numeric ", ""))}</code></td>
            <td><span class="glow-badge ${origCls}">${esc(f.origin.split(" ")[0])}</span></td>
            <td><code>${esc(range)}</code></td>
            <td><code>${st.mean ?? "—"}</code></td>
            <td>${qual}</td>
          </tr>`;
      })
      .join("");

    $$("#t1-feature-table tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const feat = state.task1.features.find((x) => x.name === tr.dataset.fname);
        if (!feat) return;
        showModal(
          feat.name,
          `
          <div class="controls-left">
            <span class="glow-badge badge-cyan">${esc(feat.dtype)}</span>
            <span class="glow-badge badge-violet">${esc(feat.origin)}</span>
            <span class="glow-badge badge-emerald">${esc(feat.group)}</span>
          </div>
          <div class="kv-box"><small>What It Measures</small><div>${esc(feat.description)}</div></div>
          <div class="kv-box"><small>Intrusion Detection Relevance</small><div>${esc(feat.justification)}</div></div>
          <div class="kv-box"><small>Real-Time Scapy Status</small><div>Linux: <b>${feat.linux_computable ? "Yes" : "No"}</b> · Raspberry Pi: <b>${feat.pi_computable ? "Yes" : "No"}</b></div></div>`
        );
      });
    });
  }

  $("#t1-search").addEventListener("input", renderTask1Table);
  $("#t1-origin-filter").addEventListener("change", () => {
    state.t1Origin = $("#t1-origin-filter").value;
    drawTask1Donut();
    renderTask1Table();
  });

  $("#btn-t1-summary").addEventListener("click", () => {
    if (!state.task1) return;
    showModal("Packet / Flow vs Derived Summary", `<div class="kv-box"><small>Architecture Summary</small><div>${esc(state.task1.summary)}</div></div>`);
  });

  $("#btn-t1-preview").addEventListener("click", () => {
    if (!state.task1) return;
    const d = state.task1;
    const head = `<thead><tr>${d.preview_columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>`;
    const body = `<tbody>${d.preview_rows
      .map((r) => `<tr>${d.preview_columns.map((c) => `<td>${esc(r[c])}</td>`).join("")}</tr>`)
      .join("")}</tbody>`;
    showModal("Raw Traffic Sample (12 Flows)", `<div class="table-wrap"><table class="data-table">${head}${body}</table></div>`);
  });

  $("#btn-regen-dataset").addEventListener("click", async () => {
    const n_rows = parseInt($("#regen-rows").value, 10);
    $("#btn-regen-dataset").disabled = true;
    try {
      const res = await API.post("/api/dataset/regenerate", { n_rows });
      state.task1 = res.payload;
      state.task4 = null;
      renderTask1(res.payload);
      refreshOverview();
    } finally {
      $("#btn-regen-dataset").disabled = false;
    }
  });

  $("#csv-upload-input").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await API.upload("/api/dataset/upload", fd);
      state.task1 = res.payload;
      state.task4 = null;
      renderTask1(res.payload);
      refreshOverview();
    } catch (err) {
      showModal("Upload Error", `<div class="alert-banner">${esc(err.message)}</div>`);
    }
  });

  // -------------------------------------------------------------------------
  // TASK 2: SCAPY FEASIBILITY
  // -------------------------------------------------------------------------
  async function loadTask2() {
    const data = await API.get("/api/task2");
    state.task2 = data;
    $("#t2-kpis").innerHTML = `
      <div class="glass-card kpi-mini"><small>Total</small><strong>${data.counts.total_features}</strong></div>
      <div class="glass-card kpi-mini"><small>Linux Server</small><strong style="color:var(--cyan)">${data.counts.linux_yes}</strong></div>
      <div class="glass-card kpi-mini"><small>Raspberry Pi</small><strong style="color:var(--emerald)">${data.counts.pi_yes}</strong></div>
      <div class="glass-card kpi-mini"><small>Excluded</small><strong style="color:var(--amber)">${data.counts.excluded_both}</strong></div>
    `;
    renderTask2Table();
  }

  function renderTask2Table() {
    if (!state.task2) return;
    const q = $("#t2-search").value.trim().toLowerCase();
    const flt = state.t2Filter;

    const rows = state.task2.table.filter((r) => {
      if (q && !r.name.toLowerCase().includes(q) && !r.reason.toLowerCase().includes(q)) return false;
      if (flt === "linux") return r.linux_computable;
      if (flt === "pi") return r.pi_computable;
      if (flt === "linux_only") return r.linux_computable && !r.pi_computable;
      if (flt === "excluded") return !r.linux_computable && !r.pi_computable;
      return true;
    });

    $("#t2-table tbody").innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td><strong>${esc(r.name)}</strong></td>
        <td><span class="glow-badge ${r.linux_computable ? "badge-emerald" : "badge-rose"}">${r.linux_computable ? "YES" : "NO"}</span></td>
        <td><span class="glow-badge ${r.pi_computable ? "badge-emerald" : "badge-rose"}">${r.pi_computable ? "YES" : "NO"}</span></td>
        <td><span class="code-chip" title="${esc(r.validation_snippet)}">${esc(r.validation_snippet)}</span></td>
        <td>
          <button class="btn btn-cyan btn-sm btn-test-scapy" data-feat="${esc(r.name)}">Test</button>
          <button class="btn btn-ghost btn-sm btn-why-feat" data-feat="${esc(r.name)}">Why</button>
        </td>
      </tr>`
      )
      .join("");

    $$(".btn-test-scapy").forEach((b) => {
      b.addEventListener("click", async () => {
        const res = await API.post("/api/task2/validate", { feature: b.dataset.feat });
        showModal(
          `Scapy Test — ${res.feature}`,
          `
          <div class="kv-box"><small>Dissected Test Flow</small><div><code>${esc(res.test_flow)}</code> (${res.packets_inspected} pkts)</div></div>
          <div class="kv-box"><small>Extracted Output</small><strong style="color:var(--emerald);font-size:18px;font-family:var(--mono)">${esc(res.extracted_value)}</strong></div>
          <div class="kv-box"><small>Validation Snippet</small><pre class="code-block">${esc(res.snippet)}</pre></div>`
        );
      });
    });

    $$(".btn-why-feat").forEach((b) => {
      b.addEventListener("click", () => {
        const r = state.task2.table.find((x) => x.name === b.dataset.feat);
        if (!r) return;
        showModal(
          `Feasibility — ${r.name}`,
          `
          <div class="controls-left">
            <span class="glow-badge ${r.linux_computable ? "badge-emerald" : "badge-rose"}">Linux: ${r.linux_computable ? "Yes" : "No"}</span>
            <span class="glow-badge ${r.pi_computable ? "badge-emerald" : "badge-rose"}">Pi: ${r.pi_computable ? "Yes" : "No"}</span>
          </div>
          <div class="kv-box"><small>Engineering Reason</small><div>${esc(r.reason)}</div></div>`
        );
      });
    });
  }

  $$("#t2-seg .seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#t2-seg .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.t2Filter = btn.dataset.flt;
      renderTask2Table();
    });
  });
  $("#t2-search").addEventListener("input", renderTask2Table);

  $("#btn-t2-why").addEventListener("click", () => {
    if (!state.task2) return;
    showModal(
      "Platform Constraints & Justifications",
      state.task2.justifications
        .map((j) => `<div class="kv-box"><small>${esc(j.title)}</small><div>${esc(j.detail)}</div></div>`)
        .join("")
    );
  });

  // -------------------------------------------------------------------------
  // TASK 3: LIVE SCAPY EXTRACTOR
  // -------------------------------------------------------------------------
  async function refreshTask3Status() {
    const st = await API.get("/api/task3/status");
    renderTask3(st);
    refreshOverview();
    if (st.running && !state.t3Timer) {
      state.t3Timer = setInterval(refreshTask3Status, 950);
    } else if (!st.running && state.t3Timer) {
      clearInterval(state.t3Timer);
      state.t3Timer = null;
    }
  }

  function renderTask3(st) {
    $("#t3-status-text").innerHTML = st.running
      ? `<span class="dot dot-emerald"></span> Live (${esc(st.platform.toUpperCase())})`
      : `<span class="dot dot-rose"></span> Idle`;
    $("#t3-hw-text").textContent = st.hardware.display_label;
    $("#t3-packets").textContent = st.packets_seen.toLocaleString();
    $("#t3-flows").textContent = st.flows_logged.toLocaleString();
    $("#t3-csv-path").textContent = `CSV: ${st.csv_rows} rows`;
    $("#btn-t3-download").href = `/api/task3/download?platform=${encodeURIComponent(st.platform)}`;

    state.t3Spark.push(st.packets_seen);
    if (state.t3Spark.length > 25) state.t3Spark.shift();
    const deltas = state.t3Spark.map((v, i) => (i === 0 ? 0 : Math.max(0, v - state.t3Spark[i - 1])));
    Charts.drawSparkline($("#chart-t3-spark"), deltas);

    if (st.last_error) {
      $("#t3-error-banner").textContent = st.last_error;
      $("#t3-error-banner").classList.remove("hidden");
    } else {
      $("#t3-error-banner").classList.add("hidden");
    }

    const flows = st.recent_flows || [];
    $("#t3-stream-table tbody").innerHTML = flows
      .map((fl, idx) => {
        const preview = Object.entries(fl.features)
          .slice(0, 5)
          .map(([k, v]) => `${k.split(" ")[0]}=${v}`)
          .join(" · ");
        return `
          <tr data-fidx="${idx}">
            <td><code>${esc(fl.timestamp)}</code></td>
            <td><strong>${esc(fl.flow_id)}</strong></td>
            <td><span class="glow-badge badge-cyan">${esc(fl.platform)} (${fl.feature_count}f)</span></td>
            <td><code class="code-chip">${esc(preview)}</code></td>
          </tr>`;
      })
      .join("");

    $$("#t3-stream-table tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const fl = flows[parseInt(tr.dataset.fidx, 10)];
        if (!fl) return;
        showModal(
          `Extracted Flow — ${fl.flow_id}`,
          `<pre class="code-block">${esc(JSON.stringify(fl.features, null, 2))}</pre>`
        );
      });
    });
  }

  $("#btn-t3-start").addEventListener("click", async () => {
    const st = await API.post("/api/task3/start", {
      platform: $("#t3-platform").value,
      mode: $("#t3-mode").value,
    });
    renderTask3(st);
    refreshOverview();
    if (!state.t3Timer) state.t3Timer = setInterval(refreshTask3Status, 950);
  });

  $("#btn-t3-stop").addEventListener("click", async () => {
    const st = await API.post("/api/task3/stop");
    renderTask3(st);
    refreshOverview();
    if (state.t3Timer) {
      clearInterval(state.t3Timer);
      state.t3Timer = null;
    }
  });

  $("#btn-t3-clear").addEventListener("click", async () => {
    state.t3Spark = [];
    const st = await API.post("/api/task3/clear");
    renderTask3(st);
    refreshOverview();
  });

  // -------------------------------------------------------------------------
  // TASK 4: PLATFORM DATASETS
  // -------------------------------------------------------------------------
  async function loadTask4() {
    const data = await API.get("/api/task4");
    state.task4 = data;
    renderTask4(data);
  }

  $("#btn-t4-prepare").addEventListener("click", async () => {
    $("#btn-t4-prepare").disabled = true;
    try {
      const data = await API.post("/api/task4/prepare", {
        scaler_type: $("#t4-scaler").value,
        imbalance_strategy: $("#t4-imbalance").value,
      });
      state.task4 = data;
      renderTask4(data);
    } finally {
      $("#btn-t4-prepare").disabled = false;
    }
  });

  function renderTask4(data) {
    $("#t4-platform-cards").innerHTML = ["linux", "pi"]
      .map((key) => {
        const r = data[key];
        const title = key === "linux" ? "Linux Server Dataset" : "Raspberry Pi Dataset";
        const cls = key === "linux" ? "badge-cyan" : "badge-emerald";
        const tot = r.splits.train + r.splits.val + r.splits.test;
        const pTr = (r.splits.train / tot) * 100;
        const pVa = (r.splits.val / tot) * 100;
        const pTe = (r.splits.test / tot) * 100;

        return `
          <div class="glass-card">
            <div class="card-top">
              <h3>${title}</h3>
              <span class="glow-badge ${cls}">${r.feature_count} features</span>
            </div>
            <div class="split-bar">
              <div class="split-train" style="width:${pTr}%"></div>
              <div class="split-val" style="width:${pVa}%"></div>
              <div class="split-test" style="width:${pTe}%"></div>
            </div>
            <div class="controls-left">
              <span class="glow-badge badge-cyan">Train ${r.splits.train.toLocaleString()}</span>
              <span class="glow-badge badge-violet">Val ${r.splits.val.toLocaleString()}</span>
              <span class="glow-badge badge-emerald">Test ${r.splits.test.toLocaleString()}</span>
              <span class="glow-badge badge-amber">Weight ${r.class_balance_train.pos_weight}</span>
            </div>
            <div class="controls-left">
              <span class="glow-badge badge-rose">Cleaned Inf: ${r.cleaning_stats.inf_replaced}</span>
              <span class="glow-badge badge-amber">NaN: ${r.cleaning_stats.nan_detected}</span>
              <button class="btn btn-ghost btn-sm btn-t4-audit" data-plat="${key}">Audit Log</button>
            </div>
            <div class="feature-chips">${r.features.map((f) => `<span class="feature-chip">${esc(f)}</span>`).join("")}</div>
          </div>`;
      })
      .join("");

    $$(".btn-t4-audit").forEach((b) => {
      b.addEventListener("click", () => {
        const r = data[b.dataset.plat];
        showModal(
          `Preprocessing Audit — ${b.dataset.plat.toUpperCase()}`,
          r.steps.map((s) => `<div class="kv-box"><small>${esc(s.step)}</small><div>${esc(s.detail)}</div></div>`).join("")
        );
      });
    });
  }

  // -------------------------------------------------------------------------
  // TASK 5: PYTORCH TRAINING
  // -------------------------------------------------------------------------
  $("#t5-epochs").addEventListener("input", () => {
    $("#t5-ep-val").textContent = $("#t5-epochs").value;
  });

  async function refreshTask5Status() {
    try {
      const st = await API.get("/api/task5/status");
      state.task5 = st;
      renderTask5(st);
      refreshOverview();
      if (st.progress.running && !state.t5Timer) {
        state.t5Timer = setInterval(refreshTask5Status, 900);
      } else if (!st.progress.running && state.t5Timer) {
        clearInterval(state.t5Timer);
        state.t5Timer = null;
      }
    } catch (err) {
      $("#t5-progress-label").textContent = `Connection error: ${err.message}`;
      if (state.t5Timer) {
        clearInterval(state.t5Timer);
        state.t5Timer = null;
      }
    }
  }

  function renderTask5(st) {
    const p = st.progress || { running: false, completed_jobs: 0, total_jobs: 6 };
    $("#t5-progress-label").textContent = p.last_error ? `Error: ${p.last_error}` : p.current_job || "Ready";
    $("#t5-progress-count").textContent = `${p.completed_jobs || 0} / ${p.total_jobs || 6}`;
    const pct = p.total_jobs ? Math.round((p.completed_jobs / p.total_jobs) * 100) : 0;
    $("#t5-progress-bar").style.width = `${pct}%`;

    $("#btn-t5-train").disabled = Boolean(p.running);
    $("#btn-t5-train").textContent = p.running ? "Training..." : "Train & Tune";

    const slots = [];
    ["linux", "pi"].forEach((pl) => ["mlp", "cnn1d", "attention"].forEach((m) => slots.push([pl, m])));

    $("#t5-models-grid").innerHTML = slots
      .map(([plat, m]) => {
        const key = `${plat}_${m}`;
        const info = (st.models || {})[key];
        const arch = (st.architectures || {})[m] || { short_name: m.toUpperCase() };
        const status = info?.status || "idle";
        const badgeCls = status === "trained" ? "badge-emerald" : status === "training" ? "badge-amber" : "badge-cyan";
        const badgeTxt =
          status === "trained"
            ? `${((info.best_val_acc || 0) * 100).toFixed(1)}%`
            : status === "training"
            ? `Epoch ${info?.history?.epoch?.length || 0}`
            : status === "queued"
            ? "Queued"
            : "Idle";
        const hasHistory = Boolean(info && info.history && info.history.epoch && info.history.epoch.length);

        return `
          <div class="glass-card">
            <div class="card-top">
              <div>
                <span class="glow-badge ${plat === "linux" ? "badge-cyan" : "badge-emerald"}">${plat.toUpperCase()}</span>
                <strong style="margin-left:6px">${esc(arch.short_name)}</strong>
              </div>
              <span class="glow-badge ${badgeCls}">${esc(badgeTxt)}</span>
            </div>
            ${
              info && info.num_params
                ? `<div class="controls-left">
                    <span class="glow-badge badge-violet">${Number(info.num_params).toLocaleString()}p</span>
                    <span class="glow-badge badge-amber">${info.train_seconds ?? "—"}s</span>
                    ${status === "trained" ? `<button class="btn btn-ghost btn-sm btn-t5-hp" data-key="${key}">Params</button>` : ""}
                   </div>
                   ${hasHistory ? `<canvas id="loss-${key}" height="135"></canvas><canvas id="acc-${key}" height="135"></canvas>` : `<div class="hint">Waiting for first epoch...</div>`}`
                : `<div class="hint">${status === "queued" ? "Queued for tuning & training..." : "Pending training..."}</div>`
            }
          </div>`;
      })
      .join("");

    slots.forEach(([plat, m]) => {
      const key = `${plat}_${m}`;
      const info = (st.models || {})[key];
      if (info && info.history && info.history.epoch && info.history.epoch.length) {
        Charts.drawCurves($(`#loss-${key}`), info.history, "loss");
        Charts.drawCurves($(`#acc-${key}`), info.history, "acc");
      }
    });

    $$(".btn-t5-hp").forEach((b) => {
      b.addEventListener("click", () => {
        const info = st.models[b.dataset.key];
        if (!info) return;
        showModal(
          `${info.platform.toUpperCase()} ${info.short_name} — Tuning & Hyperparameters`,
          `
          <div class="kv-box"><small>Best Hyperparameters</small><pre class="code-block">${esc(JSON.stringify(info.best_hparams, null, 2))}</pre></div>
          <div class="kv-box"><small>Tuning Trials</small><pre class="code-block">${esc(JSON.stringify(info.tuning_trials || [], null, 2))}</pre></div>`
        );
      });
    });
  }

  $("#btn-t5-train").addEventListener("click", async () => {
    const platforms = $$("input[name='t5-platform']:checked").map((el) => el.value);
    const models = $$("input[name='t5-model']:checked").map((el) => el.value);
    if (!platforms.length || !models.length) {
      showModal("Selection Required", `<div class="alert-banner">Select at least one platform and one architecture.</div>`);
      return;
    }
    try {
      const st = await API.post("/api/task5/train", {
        platforms,
        models,
        epochs: parseInt($("#t5-epochs").value, 10),
        batch_size: parseInt($("#t5-batch").value, 10),
        enable_tuning: $("#t5-tuning").checked,
      });
      if (!state.t5Timer) state.t5Timer = setInterval(refreshTask5Status, 900);
      renderTask5(st);
      refreshOverview();
    } catch (err) {
      $("#t5-progress-label").textContent = `Train failed: ${err.message}`;
      showModal("Training Error", `<div class="alert-banner">${esc(err.message)}</div>`);
    }
  });

  $("#btn-t5-stop").addEventListener("click", async () => {
    try {
      const st = await API.post("/api/task5/stop");
      renderTask5(st);
    } catch (err) {
      $("#t5-progress-label").textContent = `Stop failed: ${err.message}`;
    }
  });

  // -------------------------------------------------------------------------
  // TASK 6: EVALUATION & COMPARISON
  // -------------------------------------------------------------------------
  async function loadTask6() {
    const data = await API.get("/api/task6");
    state.task6 = data;
    renderTask6(data);
  }

  $("#btn-t6-evaluate").addEventListener("click", async () => {
    $("#btn-t6-evaluate").disabled = true;
    $("#btn-t6-evaluate").textContent = "Evaluating...";
    try {
      const data = await API.post("/api/task6/evaluate");
      state.task6 = data;
      renderTask6(data);
    } finally {
      $("#btn-t6-evaluate").disabled = false;
      $("#btn-t6-evaluate").textContent = "Re-Evaluate All 6";
    }
  });

  function renderTask6(data) {
    const results = [...(data.results || [])];
    const { key, dir } = state.t6Sort;
    results.sort((a, b) => (a[key] < b[key] ? -dir : a[key] > b[key] ? dir : 0));

    const a = data.analysis || {};
    const lw = a.linux_winner;
    const pw = a.pi_winner;
    $("#t6-winners-inline").innerHTML = `
      ${lw ? `<span class="glow-badge badge-cyan">Linux Best: ${esc(lw.model_name)} (${lw.f1_score}% F1)</span>` : ""}
      ${pw ? `<span class="glow-badge badge-emerald">Pi Best: ${esc(pw.model_name)} (${pw.f1_score}% F1 · ${pw.inference_ms}ms)</span>` : ""}
    `;

    $("#t6-metrics-table tbody").innerHTML = results
      .map(
        (r) => `
      <tr>
        <td><span class="glow-badge ${r.platform === "linux" ? "badge-cyan" : "badge-emerald"}">${esc(r.platform_label)}</span></td>
        <td><strong>${esc(r.model_name)}</strong></td>
        <td><span class="inline-meter"><i style="width:${r.accuracy}%"></i></span>${r.accuracy}%</td>
        <td>${r.precision}%</td>
        <td>${r.recall}%</td>
        <td><strong>${r.f1_score}%</strong></td>
        <td>${r.roc_auc}%</td>
        <td><code>${r.inference_ms}ms</code></td>
        <td>${r.disk_size_kb} KB</td>
        <td>${r.memory_kb} KB</td>
      </tr>`
      )
      .join("");

    Charts.drawTradeoffChart($("#chart-t6-tradeoff"), results);
    Charts.drawRocChart($("#chart-t6-roc"), results);

    $("#t6-cm-grid").innerHTML = results
      .map((r) => {
        const cm = r.confusion_matrix;
        return `
          <div class="cm-card">
            <div class="card-top">
              <strong>${esc(r.platform.toUpperCase())} · ${esc(r.model_name)}</strong>
              <span class="glow-badge badge-cyan">${r.f1_score}%</span>
            </div>
            <div class="cm-grid">
              <div class="cm-cell" style="background:rgba(16,185,129,0.14)"><small>TN</small><strong>${cm.tn}</strong></div>
              <div class="cm-cell" style="background:rgba(245,158,11,0.14)"><small>FP</small><strong>${cm.fp}</strong></div>
              <div class="cm-cell" style="background:rgba(244,63,94,0.14)"><small>FN</small><strong>${cm.fn}</strong></div>
              <div class="cm-cell" style="background:rgba(6,182,212,0.16)"><small>TP</small><strong>${cm.tp}</strong></div>
            </div>
          </div>`;
      })
      .join("");
  }

  $("#btn-t6-insights").addEventListener("click", () => {
    const bullets = state.task6?.analysis?.bullets || [];
    showModal(
      "Model Comparison & Trade-Off Insights",
      bullets.map((b) => `<div class="kv-box"><div>${esc(b)}</div></div>`).join("")
    );
  });

  $$("#t6-metrics-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.t6Sort.key === k) state.t6Sort.dir *= -1;
      else state.t6Sort = { key: k, dir: -1 };
      if (state.task6) renderTask6(state.task6);
    });
  });

  // Boot
  loadTask1();
  refreshOverview();
})();

(() => {
  const state = {
    projectId: null,
    views: [],
    activeViewId: null,
    tool: "corners", // 'corners' | 'brush-fg' | 'brush-bg'
    draggingCornerIdx: -1,
    painting: false,
    lastPaintPt: null,
    photoImg: null,
    maskImg: null,
    fgCanvas: document.createElement("canvas"),
    bgCanvas: document.createElement("canvas"),
    viewer3d: null,
  };

  // DOM elements
  const editCanvas = document.getElementById("edit-canvas");
  const ctx = editCanvas.getContext("2d");
  const canvasEmpty = document.getElementById("canvas-empty");
  const viewsList = document.getElementById("views-list");
  const viewsCount = document.getElementById("views-count");
  const calibratedCount = document.getElementById("calibrated-count");
  const statusBanner = document.getElementById("status-banner");
  const viewMetrics = document.getElementById("view-metrics");

  const matWInput = document.getElementById("mat-width-cm");
  const matHInput = document.getElementById("mat-height-cm");
  const chkSnap = document.getElementById("chk-snap");
  const chkShowGrid = document.getElementById("chk-show-grid");
  const chkShowMask = document.getElementById("chk-show-mask");
  const segModeSel = document.getElementById("seg-mode");
  const segSensInput = document.getElementById("seg-sens");
  const segSensVal = document.getElementById("seg-sens-val");

  const reconResSel = document.getElementById("recon-res");
  const reconTolSel = document.getElementById("recon-tol");
  const chkFlatten = document.getElementById("chk-flatten");
  const meshStatsEl = document.getElementById("mesh-stats");
  const exportNameInput = document.getElementById("export-name");
  const exportScaleInput = document.getElementById("export-scale");
  const dlButtons = Array.from(document.querySelectorAll(".dl-btn"));

  function setStatus(msg, isError = false) {
    statusBanner.textContent = msg;
    statusBanner.style.color = isError ? "#f87171" : "#94a3b8";
  }

  function getActiveView() {
    return state.views.find((v) => v.view_id === state.activeViewId) || null;
  }

  function replaceViewSummary(updated) {
    const idx = state.views.findIndex((v) => v.view_id === updated.view_id);
    if (idx >= 0) state.views[idx] = updated;
    renderViewsList();
    updateViewMetrics();
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `Error HTTP ${res.status}`;
      try {
        const body = await res.json();
        if (body.detail) detail = body.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  async function initProject() {
    const data = await apiJson("/api/projects", { method: "POST" });
    state.projectId = data.project_id;
    state.viewer3d = new window.Viewer3D(document.getElementById("viewer-canvas"));
    setStatus("Proyecto listo. Sube tus fotos o carga el ejemplo.");
  }

  function renderViewsList() {
    viewsCount.textContent = String(state.views.length);
    const calCount = state.views.filter((v) => v.calibrated).length;
    calibratedCount.textContent = `${calCount} calibradas`;
    calibratedCount.className =
      calCount >= 2 ? "pill pill-ok" : "pill pill-muted";

    if (state.views.length === 0) {
      viewsList.innerHTML =
        '<div class="empty-list">Sube entre 6 y 24 fotos tomadas alrededor del objeto o carga el ejemplo de prueba.</div>';
      return;
    }

    viewsList.innerHTML = "";
    state.views.forEach((v, i) => {
      const item = document.createElement("div");
      item.className =
        "view-item" + (v.view_id === state.activeViewId ? " active" : "");

      const meta = document.createElement("div");
      meta.className = "view-meta";

      const title = document.createElement("div");
      title.className = "view-name";
      title.textContent = `${i + 1}. ${v.filename}`;

      const sub = document.createElement("div");
      sub.className = "view-sub";
      const errStr = v.calibration
        ? `Calibrada (±${v.calibration.reprojection_error_px} px)`
        : "Sin calibrar";
      sub.textContent = `${errStr} · Silueta ${v.fg_percent}%`;

      meta.appendChild(title);
      meta.appendChild(sub);

      const delBtn = document.createElement("button");
      delBtn.className = "view-del";
      delBtn.title = "Eliminar vista";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await deleteView(v.view_id);
      });

      item.appendChild(meta);
      item.appendChild(delBtn);
      item.addEventListener("click", () => selectView(v.view_id));
      viewsList.appendChild(item);
    });
  }

  function updateViewMetrics() {
    const v = getActiveView();
    if (!v) {
      viewMetrics.textContent = "Selecciona una vista";
      return;
    }
    if (v.calibration) {
      const c = v.calibration.camera_center_mm;
      viewMetrics.textContent =
        `Tapete ${v.mat_width_cm}×${v.mat_height_cm} cm · Error ${v.calibration.reprojection_error_px} px · ` +
        `Cámara (${c[0]}, ${c[1]}, ${c[2]}) mm · Silueta ${v.fg_percent}%`;
    } else {
      viewMetrics.textContent = "Ajusta las 4 esquinas sobre el tapete para calibrar";
    }
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url + (url.includes("?") ? "&" : "?") + "t=" + Date.now();
    });
  }

  async function selectView(vid) {
    state.activeViewId = vid;
    const v = getActiveView();
    renderViewsList();
    updateViewMetrics();

    if (!v) {
      canvasEmpty.style.display = "block";
      editCanvas.width = 0;
      editCanvas.height = 0;
      return;
    }

    canvasEmpty.style.display = "none";
    matWInput.value = v.mat_width_cm;
    matHInput.value = v.mat_height_cm;
    segModeSel.value = v.seg_mode === "chroma" ? "chroma" : "auto";
    segSensInput.value = v.seg_sensitivity;
    segSensVal.textContent = Number(v.seg_sensitivity).toFixed(2);

    editCanvas.width = v.width;
    editCanvas.height = v.height;
    resetStrokeCanvases(v.width, v.height);

    const [pImg, mImg] = await Promise.all([
      loadImage(`/api/projects/${state.projectId}/photos/${vid}/image`),
      loadImage(`/api/projects/${state.projectId}/photos/${vid}/mask`),
    ]);
    state.photoImg = pImg;
    state.maskImg = mImg;
    renderEditCanvas();
  }

  function resetStrokeCanvases(w, h) {
    state.fgCanvas.width = w;
    state.fgCanvas.height = h;
    state.bgCanvas.width = w;
    state.bgCanvas.height = h;
  }

  function hasCanvasInk(canvas) {
    const c = canvas.getContext("2d");
    const data = c.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let i = 3; i < data.length; i += 16) {
      if (data[i] > 0) return true;
    }
    return false;
  }

  function renderEditCanvas() {
    const v = getActiveView();
    if (!v || !state.photoImg) return;

    ctx.clearRect(0, 0, editCanvas.width, editCanvas.height);
    ctx.drawImage(state.photoImg, 0, 0);

    if (chkShowMask.checked && state.maskImg) {
      ctx.drawImage(state.maskImg, 0, 0);
    }

    // Draw user brush strokes
    ctx.save();
    ctx.globalAlpha = 0.65;
    ctx.drawImage(state.fgCanvas, 0, 0);
    ctx.drawImage(state.bgCanvas, 0, 0);
    ctx.restore();

    // Draw projected 1cm grid + 3D axes
    if (chkShowGrid.checked && v.grid_overlay) {
      const { lines, axes } = v.grid_overlay;
      ctx.save();
      for (const ln of lines) {
        ctx.beginPath();
        ctx.moveTo(ln.x1, ln.y1);
        ctx.lineTo(ln.x2, ln.y2);
        ctx.strokeStyle = ln.major
          ? "rgba(250, 204, 21, 0.85)"
          : "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = ln.major ? 2 : 1;
        ctx.stroke();
      }
      if (axes) {
        const drawAxis = (toPt, color, label) => {
          ctx.beginPath();
          ctx.moveTo(axes.origin[0], axes.origin[1]);
          ctx.lineTo(toPt[0], toPt[1]);
          ctx.strokeStyle = color;
          ctx.lineWidth = 3;
          ctx.stroke();
          ctx.fillStyle = color;
          ctx.font = "bold 13px sans-serif";
          ctx.fillText(label, toPt[0] + 4, toPt[1] - 4);
        };
        drawAxis(axes.x, "#ef4444", "X");
        drawAxis(axes.y, "#22c55e", "Y");
        drawAxis(axes.z, "#60a5fa", "Z");
      }
      ctx.restore();
    }

    // Draw draggable quad corners
    const corners = v.corners_px;
    if (corners && corners.length === 4) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(corners[0][0], corners[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
      ctx.closePath();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.8)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      const labels = ["1 F-Izq", "2 F-Der", "3 T-Der", "4 T-Izq"];
      corners.forEach((pt, idx) => {
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 8, 0, Math.PI * 2);
        ctx.fillStyle = idx === 0 ? "#ef4444" : "#f59e0b";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();

        ctx.font = "bold 13px sans-serif";
        ctx.fillStyle = "rgba(12, 17, 27, 0.85)";
        ctx.fillRect(pt[0] + 10, pt[1] - 18, 56, 18);
        ctx.fillStyle = "#fff";
        ctx.fillText(labels[idx], pt[0] + 13, pt[1] - 5);
      });
      ctx.restore();
    }
  }

  function canvasCoords(evt) {
    const rect = editCanvas.getBoundingClientRect();
    return [
      ((evt.clientX - rect.left) * editCanvas.width) / Math.max(1, rect.width),
      ((evt.clientY - rect.top) * editCanvas.height) / Math.max(1, rect.height),
    ];
  }

  function paintStrokeSegment(targetCanvas, color, p0, p1) {
    const c = targetCanvas.getContext("2d");
    c.strokeStyle = color;
    c.fillStyle = color;
    c.lineCap = "round";
    c.lineJoin = "round";
    const radius = Math.max(8, Math.round(Math.max(editCanvas.width, editCanvas.height) * 0.012));
    c.lineWidth = radius * 2;
    c.beginPath();
    c.moveTo(p0[0], p0[1]);
    c.lineTo(p1[0], p1[1]);
    c.stroke();
  }

  editCanvas.addEventListener("mousedown", (e) => {
    const v = getActiveView();
    if (!v) return;
    const [x, y] = canvasCoords(e);

    if (state.tool === "corners") {
      let bestIdx = -1;
      let bestDist = 26;
      v.corners_px.forEach((pt, idx) => {
        const d = Math.hypot(pt[0] - x, pt[1] - y);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = idx;
        }
      });
      if (bestIdx >= 0) {
        state.draggingCornerIdx = bestIdx;
      }
    } else {
      state.painting = true;
      state.lastPaintPt = [x, y];
      const target = state.tool === "brush-fg" ? state.fgCanvas : state.bgCanvas;
      const col = state.tool === "brush-fg" ? "#22c55e" : "#ef4444";
      paintStrokeSegment(target, col, [x, y], [x + 0.1, y + 0.1]);
      renderEditCanvas();
    }
  });

  window.addEventListener("mousemove", (e) => {
    const v = getActiveView();
    if (!v) return;
    if (state.draggingCornerIdx >= 0) {
      const [x, y] = canvasCoords(e);
      v.corners_px[state.draggingCornerIdx] = [
        Math.max(0, Math.min(v.width - 1, x)),
        Math.max(0, Math.min(v.height - 1, y)),
      ];
      renderEditCanvas();
    } else if (state.painting) {
      const [x, y] = canvasCoords(e);
      const target = state.tool === "brush-fg" ? state.fgCanvas : state.bgCanvas;
      const col = state.tool === "brush-fg" ? "#22c55e" : "#ef4444";
      paintStrokeSegment(target, col, state.lastPaintPt, [x, y]);
      state.lastPaintPt = [x, y];
      renderEditCanvas();
    }
  });

  window.addEventListener("mouseup", async () => {
    const v = getActiveView();
    if (!v) return;

    if (state.draggingCornerIdx >= 0) {
      const idx = state.draggingCornerIdx;
      state.draggingCornerIdx = -1;
      try {
        if (chkSnap.checked) {
          const pt = v.corners_px[idx];
          const snapRes = await apiJson(
            `/api/projects/${state.projectId}/photos/${v.view_id}/snap-corner`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ x: pt[0], y: pt[1], radius: 22 }),
            }
          );
          if (snapRes.snapped) {
            v.corners_px[idx] = [snapRes.x, snapRes.y];
          }
        }
        await calibrateActiveView();
      } catch (err) {
        setStatus(err.message, true);
      }
    } else if (state.painting) {
      state.painting = false;
      state.lastPaintPt = null;
      await runSegmentation(true);
    }
  });

  async function calibrateActiveView() {
    const v = getActiveView();
    if (!v) return;
    const wCm = parseFloat(matWInput.value) || 14;
    const hCm = parseFloat(matHInput.value) || 14;
    setStatus("Calibrando cámara...");
    const updated = await apiJson(
      `/api/projects/${state.projectId}/photos/${v.view_id}/calibrate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          corners_px: v.corners_px,
          mat_width_cm: wCm,
          mat_height_cm: hCm,
        }),
      }
    );
    replaceViewSummary(updated);
    renderEditCanvas();
    setStatus(`Vista calibrada (±${updated.calibration.reprojection_error_px} px).`);
  }

  async function runSegmentation(useStrokes = true) {
    const v = getActiveView();
    if (!v) return;
    setStatus("Calculando silueta...");
    const payload = {
      mode: segModeSel.value,
      sensitivity: parseFloat(segSensInput.value),
    };
    if (useStrokes) {
      if (hasCanvasInk(state.fgCanvas)) {
        payload.fg_strokes_b64 = state.fgCanvas.toDataURL("image/png");
      }
      if (hasCanvasInk(state.bgCanvas)) {
        payload.bg_strokes_b64 = state.bgCanvas.toDataURL("image/png");
      }
    }
    const updated = await apiJson(
      `/api/projects/${state.projectId}/photos/${v.view_id}/segment`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
    replaceViewSummary(updated);
    state.maskImg = await loadImage(
      `/api/projects/${state.projectId}/photos/${v.view_id}/mask`
    );
    renderEditCanvas();
    setStatus(`Silueta actualizada (${updated.fg_percent}% del área).`);
  }

  async function deleteView(vid) {
    await apiJson(`/api/projects/${state.projectId}/photos/${vid}`, {
      method: "DELETE",
    });
    state.views = state.views.filter((v) => v.view_id !== vid);
    if (state.activeViewId === vid) {
      state.activeViewId = state.views.length ? state.views[0].view_id : null;
      await selectView(state.activeViewId);
    } else {
      renderViewsList();
    }
  }

  // Upload photos
  document.getElementById("file-input").addEventListener("change", async (e) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    const form = new FormData();
    for (const f of files) form.append("files", f);

    const wCm = parseFloat(matWInput.value) || 14;
    const hCm = parseFloat(matHInput.value) || 14;
    setStatus(`Subiendo y procesando ${files.length} foto(s)...`);
    try {
      const res = await apiJson(
        `/api/projects/${state.projectId}/photos?mat_width_cm=${wCm}&mat_height_cm=${hCm}`,
        { method: "POST", body: form }
      );
      state.views.push(...res.views);
      if (!state.activeViewId && state.views.length > 0) {
        await selectView(state.views[0].view_id);
      } else {
        renderViewsList();
      }
      setStatus(`${res.views.length} foto(s) cargadas. Ajusta las esquinas si hace falta.`);
    } catch (err) {
      setStatus(err.message, true);
    } finally {
      e.target.value = "";
    }
  });

  // Load demo dataset
  document.getElementById("btn-demo").addEventListener("click", async () => {
    setStatus("Generando 12 vistas de ejemplo sobre tapete de 1 cm...");
    try {
      const res = await apiJson(`/api/projects/${state.projectId}/demo`, {
        method: "POST",
      });
      state.views = res.views;
      await selectView(state.views[0].view_id);
      setStatus("Ejemplo cargado (12 vistas sobre tapete 14×14 cm). Ve a '2. Modelo 3D y descarga'.");
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  document.getElementById("btn-apply-dims-all").addEventListener("click", async () => {
    if (state.views.length === 0) return;
    const wCm = parseFloat(matWInput.value) || 14;
    const hCm = parseFloat(matHInput.value) || 14;
    setStatus(`Recalibrando ${state.views.length} vista(s) a ${wCm}×${hCm} cm...`);
    try {
      for (const v of state.views) {
        const updated = await apiJson(
          `/api/projects/${state.projectId}/photos/${v.view_id}/calibrate`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              corners_px: v.corners_px,
              mat_width_cm: wCm,
              mat_height_cm: hCm,
            }),
          }
        );
        replaceViewSummary(updated);
      }
      renderEditCanvas();
      setStatus(`Medidas ${wCm}×${hCm} cm aplicadas a todas las vistas.`);
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  // Tool & tab switching
  document.querySelectorAll(".tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.tool = btn.dataset.tool;
    });
  });

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(tab.dataset.tab).classList.add("active");
    });
  });

  chkShowGrid.addEventListener("change", renderEditCanvas);
  chkShowMask.addEventListener("change", renderEditCanvas);
  segSensInput.addEventListener("input", () => {
    segSensVal.textContent = Number(segSensInput.value).toFixed(2);
  });
  document.getElementById("btn-resegment").addEventListener("click", () => {
    runSegmentation(true).catch((err) => setStatus(err.message, true));
  });
  document.getElementById("btn-clear-strokes").addEventListener("click", () => {
    const v = getActiveView();
    if (!v) return;
    resetStrokeCanvases(v.width, v.height);
    runSegmentation(false).catch((err) => setStatus(err.message, true));
  });

  function decodeFloat32B64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  // Reconstruct 3D model
  document.getElementById("btn-reconstruct").addEventListener("click", async () => {
    setStatus("Reconstruyendo volumen 3D desde todas las vistas calibradas...");
    try {
      const res = await apiJson(`/api/projects/${state.projectId}/reconstruct`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          resolution: parseInt(reconResSel.value, 10),
          tolerance_views: parseInt(reconTolSel.value, 10),
          smooth_iterations: 6,
          flatten_base: chkFlatten.checked,
        }),
      });

      const pos = decodeFloat32B64(res.mesh.positions_b64);
      const norm = decodeFloat32B64(res.mesh.normals_b64);
      state.viewer3d.setMesh(pos, norm, res.mesh.bounds_mm);

      const s = res.stats;
      const d = s.dimensions_mm;
      meshStatsEl.innerHTML = `
        <div class="stat-box wide">
          <div class="stat-label">Dimensiones reales (X × Y × Z)</div>
          <div class="stat-val">${d[0]} × ${d[1]} × ${d[2]} mm</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Volumen estimado</div>
          <div class="stat-val">${s.volume_cm3} cm³</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Triángulos</div>
          <div class="stat-val">${s.faces.toLocaleString()}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Resolución vóxel</div>
          <div class="stat-val">${s.voxel_size_mm} mm</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Malla imprimible</div>
          <div class="stat-val" style="color:${s.is_watertight ? "#22c55e" : "#f59e0b"}">
            ${s.is_watertight ? "Cerrada ✓" : "Revisar"}
          </div>
        </div>
      `;

      dlButtons.forEach((b) => (b.disabled = false));
      setStatus(`Modelo 3D listo (${d[0]}×${d[1]}×${d[2]} mm, ${s.faces} triángulos).`);
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  // 3D Viewer controls
  document.getElementById("btn-3d-reset").addEventListener("click", () => {
    state.viewer3d.resetView();
  });
  document.getElementById("btn-3d-wire").addEventListener("click", (e) => {
    state.viewer3d.wireframe = !state.viewer3d.wireframe;
    e.target.textContent = state.viewer3d.wireframe ? "Sólido" : "Malla";
  });
  document.getElementById("btn-3d-spin").addEventListener("click", (e) => {
    state.viewer3d.autoRotate = !state.viewer3d.autoRotate;
    e.target.textContent = state.viewer3d.autoRotate ? "Pausar giro" : "Girar";
  });

  // Downloads
  dlButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const fmt = btn.dataset.fmt;
      const scale = parseFloat(exportScaleInput.value) || 1.0;
      const name = encodeURIComponent(exportNameInput.value.trim() || "objeto_3d");
      const url = `/api/projects/${state.projectId}/download/${fmt}?scale=${scale}&name=${name}`;
      const a = document.createElement("a");
      a.href = url;
      a.download = "";
      document.body.appendChild(a);
      a.click();
      a.remove();
    });
  });

  initProject().catch((err) => setStatus("Error iniciando: " + err.message, true));
})();

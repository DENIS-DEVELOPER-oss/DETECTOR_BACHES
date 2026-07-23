/*
 * Dashboard reescrito con Vue 3 (Options API + Composition minimal).
 *
 * Ventajas sobre el JS vanilla anterior:
 *  - Reactividad: cambio en filtros re-renderiza automáticamente lo derivado
 *  - Tabla con búsqueda live y filtro por severidad
 *  - Contadores KPI con animación easing (transiciones Vue)
 *  - Auto-refresh opcional (toggle)
 *  - Estado de loading real durante el fetch
 *
 * Vue 3 se carga desde CDN — sin npm, sin build, sin node_modules.
 * Los tres charts siguen usando Chart.js directamente (no vue-chartjs) porque
 * es más simple y ya lo teníamos funcionando; los actualizo con watchers.
 */

const { createApp, ref, computed, onMounted, onBeforeUnmount, watch, nextTick } = Vue;

// Paleta consistente con el CSS de la app (variables --amber, --info, etc.)
const COLORS = {
  ink: "#111827",
  amber: "#ea580c",
  info: "#2563eb",
  navy: "#1e40af",
  warning: "#d97706",
  danger: "#dc2626",
  success: "#16a34a",
  teal: "#0d9488",
  subtle: "#9ca3af",
};

// Configuración global de Chart.js (fuente/color base coherentes con la app).
Chart.defaults.font.family = '-apple-system, "Segoe UI", Arial, sans-serif';
Chart.defaults.font.size = 11;
Chart.defaults.color = COLORS.ink;
Chart.defaults.borderColor = "#e7e5e0";

createApp({
  delimiters: ["[[", "]]"],   // evita conflicto con Jinja2 ({{ }})

  setup() {
    // ---- Estado reactivo ----
    const stats = ref(null);           // datos crudos del endpoint
    const loading = ref(false);
    const error = ref(null);
    const autoRefresh = ref(false);
    const autoRefreshInterval = 30000; // 30 s
    const search = ref("");            // filtro de la tabla de últimas
    const severityFilter = ref("all"); // "all" | "leve" | "moderado" | "grave"

    // Instancias de Chart.js (fuera de reactividad; Vue no las trackea)
    const charts = {};
    let autoTimer = null;

    // ---- Derivados computados ----

    // Lista filtrada de "últimas detecciones" según búsqueda + severidad.
    // Esta reactividad es lo bueno de Vue: cambio el search y la tabla se
    // re-renderiza sola sin manejo manual del DOM.
    const filteredRecent = computed(() => {
      if (!stats.value?.recent) return [];
      const q = search.value.toLowerCase().trim();
      return stats.value.recent.filter(r => {
        if (severityFilter.value !== "all" && r.severity !== severityFilter.value) {
          return false;
        }
        if (!q) return true;
        const gps = r.location
          ? `${r.location.latitude.toFixed(3)}, ${r.location.longitude.toFixed(3)}`
          : "sin gps";
        return (
          String(r.id).includes(q) ||
          r.captured_at.toLowerCase().includes(q) ||
          r.severity.toLowerCase().includes(q) ||
          gps.includes(q)
        );
      });
    });

    // Total de detecciones ponderadas por severidad (KPI derivado).
    const criticalityScore = computed(() => {
      if (!stats.value?.database?.severity) return 0;
      const s = stats.value.database.severity;
      return s.grave * 3 + s.moderado * 2 + s.leve * 1;
    });

    // ---- Métodos ----

    async function refresh() {
      loading.value = true;
      error.value = null;
      try {
        const res = await fetch("/dashboard/api/stats");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        stats.value = await res.json();
        // Actualizar los charts en el siguiente tick (después de re-render)
        await nextTick();
        updateCharts();
      } catch (err) {
        error.value = err.message;
      } finally {
        loading.value = false;
      }
    }

    function toggleAutoRefresh() {
      autoRefresh.value = !autoRefresh.value;
      if (autoRefresh.value) {
        autoTimer = setInterval(refresh, autoRefreshInterval);
      } else if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
      }
    }

    // ---- Charts (mismo Chart.js que antes, pero manejado en lifecycle Vue) ----

    function ensureChart(id, config) {
      const ctx = document.getElementById(id);
      if (!ctx) return null;
      if (charts[id]) charts[id].destroy();
      charts[id] = new Chart(ctx, config);
      return charts[id];
    }

    function updateCharts() {
      const s = stats.value;
      if (!s) return;

      // Chart pérdidas del entrenamiento (líneas train + val)
      if (s.training?.available && s.training.losses) {
        const l = s.training.losses;
        ensureChart("chart-losses", {
          type: "line",
          data: {
            labels: s.training.epochs,
            datasets: [
              { label: "box (train)", data: l.box,     borderColor: COLORS.info,    backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
              { label: "cls (train)", data: l.cls,     borderColor: COLORS.amber,   backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
              { label: "dfl (train)", data: l.dfl,     borderColor: COLORS.subtle,  backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
              { label: "box (val)",   data: l.val_box, borderColor: COLORS.info,    backgroundColor: "transparent", pointRadius: 0, borderWidth: 1.5, borderDash: [5, 3] },
              { label: "cls (val)",   data: l.val_cls, borderColor: COLORS.amber,   backgroundColor: "transparent", pointRadius: 0, borderWidth: 1.5, borderDash: [5, 3] },
              { label: "dfl (val)",   data: l.val_dfl, borderColor: COLORS.subtle,  backgroundColor: "transparent", pointRadius: 0, borderWidth: 1.5, borderDash: [5, 3] },
            ],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { intersect: false, mode: "index" },
            plugins: { legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 2 } } },
            scales: {
              x: { grid: { display: false }, title: { display: true, text: "Época" } },
              y: { grid: { color: "#f1f5f9" } },
            },
          },
        });
      }

      // Chart análisis - distribución de confianza
      if (s.analysis?.confidence_dist?.length) {
        ensureChart("chart-confidence", {
          type: "bar",
          data: {
            labels: s.analysis.confidence_dist.map(b => b.range),
            datasets: [{
              label: "Registros",
              data: s.analysis.confidence_dist.map(b => b.count),
              backgroundColor: COLORS.navy,
              borderRadius: 2,
            }],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { grid: { display: false }, title: { display: true, text: "Rango de confianza" } },
              y: { grid: { color: "#f1f5f9" }, ticks: { precision: 0 } },
            },
          },
        });
      }

      // Chart análisis - crecimiento acumulado (area)
      if (s.analysis?.cumulative_daily?.length) {
        ensureChart("chart-cumulative", {
          type: "line",
          data: {
            labels: s.analysis.cumulative_daily.map(d => d.date.slice(5)),
            datasets: [{
              label: "Acumulado",
              data: s.analysis.cumulative_daily.map(d => d.cumulative),
              borderColor: COLORS.amber,
              backgroundColor: "rgba(37, 99, 235, 0.08)",
              fill: true,
              pointRadius: 0,
              borderWidth: 2,
              tension: 0.25,
            }],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { grid: { display: false } },
              y: { grid: { color: "#f1f5f9" }, ticks: { precision: 0 } },
            },
          },
        });
      }

      // Chart análisis - histograma de densidad
      if (s.analysis?.detections_hist?.length) {
        ensureChart("chart-density", {
          type: "bar",
          data: {
            labels: s.analysis.detections_hist.map(r => r.detections + " det"),
            datasets: [{
              label: "Imágenes",
              data: s.analysis.detections_hist.map(r => r.images),
              backgroundColor: COLORS.teal,
              borderRadius: 2,
            }],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { grid: { display: false } },
              y: { grid: { color: "#f1f5f9" }, ticks: { precision: 0 } },
            },
          },
        });
      }

      // Chart entrenamiento (líneas) — el original
      if (s.training?.available) {
        ensureChart("chart-training", {
          type: "line",
          data: {
            labels: s.training.epochs,
            datasets: [
              { label: "Precision", data: s.training.precision, borderColor: "#1e3a5f",
                backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
              { label: "Recall", data: s.training.recall, borderColor: COLORS.amber,
                backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
              { label: "mAP50", data: s.training.map50, borderColor: COLORS.danger,
                backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
              { label: "mAP50-95", data: s.training.map50_95, borderColor: COLORS.success,
                backgroundColor: "transparent", pointRadius: 0, borderWidth: 2 },
            ],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { intersect: false, mode: "index" },
            plugins: { legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 2 } } },
            scales: {
              x: { grid: { display: false }, title: { display: true, text: "Época" } },
              y: { min: 0, max: 1, grid: { color: "#f1f5f9" } },
            },
          },
        });
      }

      // Chart severidad (donut)
      const sev = s.database.severity;
      ensureChart("chart-severity", {
        type: "doughnut",
        data: {
          labels: ["Leve", "Moderado", "Grave"],
          datasets: [{
            data: [sev.leve, sev.moderado, sev.grave],
            backgroundColor: [COLORS.info, COLORS.warning, COLORS.danger],
            borderWidth: 2, borderColor: "#ffffff",
          }],
        },
        options: {
          responsive: true, maintainAspectRatio: false, cutout: "62%",
          plugins: { legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 10 } } },
        },
      });

      // Chart daily (barras)
      const daily = s.time_series.daily;
      ensureChart("chart-daily", {
        type: "bar",
        data: {
          labels: daily.map(d => d.date.slice(5)),
          datasets: [{
            label: "Baches", data: daily.map(d => d.count),
            backgroundColor: "#1e3a5f", borderRadius: 2,
          }],
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { display: false } },
            y: { grid: { color: "#f1f5f9" }, ticks: { precision: 0 } },
          },
        },
      });

      // Chart hourly (barras)
      const hourly = s.time_series.hourly;
      ensureChart("chart-hourly", {
        type: "bar",
        data: {
          labels: hourly.map(h => String(h.hour).padStart(2, "0") + "h"),
          datasets: [{
            label: "Baches", data: hourly.map(h => h.count),
            backgroundColor: COLORS.amber, borderRadius: 2,
          }],
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { display: false }, ticks: { autoSkip: true, maxTicksLimit: 12 } },
            y: { grid: { color: "#f1f5f9" }, ticks: { precision: 0 } },
          },
        },
      });
    }

    // ---- Watchers ----
    // Cuando cambia el filtro de severidad, re-anima el donut resaltando la sección.
    // (Simple demo — se puede extender a filtrar todo el dashboard.)

    // ---- Helpers de formato ----
    function fmtPct(v) {
      if (v == null) return "—";
      return (v * 100).toFixed(1) + "%";
    }
    function fmtMs(v) {
      if (v == null) return "—";
      return v.toFixed(1) + " ms";
    }
    function fmtCoord(loc) {
      if (!loc) return "sin GPS";
      return `${loc.latitude.toFixed(3)}, ${loc.longitude.toFixed(3)}`;
    }
    function shortSampleId(id) {
      if (!id) return "—";
      return id.slice(0, 8) + "…" + id.slice(-4);
    }

    // ---- Lifecycle ----
    onMounted(() => {
      refresh();
    });

    onBeforeUnmount(() => {
      if (autoTimer) clearInterval(autoTimer);
      Object.values(charts).forEach(c => c.destroy());
    });

    return {
      // estado
      stats, loading, error, autoRefresh, search, severityFilter,
      // computados
      filteredRecent, criticalityScore,
      // métodos
      refresh, toggleAutoRefresh,
      // helpers
      fmtPct, fmtMs, fmtCoord, shortSampleId,
    };
  },
}).mount("#dashboard-app");

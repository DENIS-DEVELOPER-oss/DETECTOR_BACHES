/*
 * Stream MJPEG en vivo desde /camara/vivo/stream + captura puntual con GPS.
 *
 * El stream muestra un flujo continuo de frames anotados. Cuando el operador
 * ve un bache, presiona "Capturar frame" y:
 *   1. El navegador solicita/lee la Geolocation API del cliente
 *   2. Se hace POST a /camara/vivo/snapshot con las coords
 *   3. El backend toma UN frame de la webcam, lo procesa y lo guarda
 *      como PotholeRecord georreferenciado
 *
 * Diseño: la ubicación es la del CLIENTE, no la de la cámara. Tiene sentido
 * cuando el operador está in-situ (la webcam está montada donde él está).
 */
(() => {
  "use strict";

  const img         = document.getElementById("stream");
  const startBtn    = document.getElementById("start");
  const stopBtn     = document.getElementById("stop");
  const snapshotBtn = document.getElementById("snapshot");
  const confInput   = document.getElementById("confidence");
  const deviceInput = document.getElementById("device");

  const gpsStatus = document.getElementById("gps-status");
  const gpsCoords = document.getElementById("gps-coords");
  const gpsRefreshBtn = document.getElementById("gps-refresh");

  const resultBox = document.getElementById("live-result");
  const rCount    = document.getElementById("r-count");
  const rImage    = document.getElementById("r-image");
  const rSeverity = document.getElementById("r-severity");
  const rSeverityWrap = document.getElementById("r-severity-wrap");

  let watchId = null;
  let currentLat = null;
  let currentLon = null;

  const notify = (msg, type) => {
    if (typeof window.toast === "function") window.toast(msg, type);
  };

  // ---------- Geolocation ----------

  function setGpsUI(state, lat, lon) {
    if (state === "ok") {
      gpsStatus.textContent = "GPS activo";
      gpsStatus.className = "gps-badge gps-ok";
      gpsCoords.textContent = `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
    } else if (state === "requesting") {
      gpsStatus.textContent = "Solicitando…";
      gpsStatus.className = "gps-badge gps-loading";
      gpsCoords.textContent = "—";
    } else {
      gpsStatus.textContent = state === "denied" ? "Denegado" : "Sin GPS";
      gpsStatus.className = "gps-badge gps-error";
      gpsCoords.textContent = "—";
    }
  }

  function requestGeolocation() {
    if (!("geolocation" in navigator)) {
      setGpsUI("unsupported");
      return;
    }
    setGpsUI("requesting");
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
    watchId = navigator.geolocation.watchPosition(
      (pos) => {
        currentLat = pos.coords.latitude;
        currentLon = pos.coords.longitude;
        setGpsUI("ok", currentLat, currentLon);
      },
      (err) => {
        if (err.code === err.PERMISSION_DENIED) setGpsUI("denied");
        else setGpsUI("error");
      },
      { enableHighAccuracy: true, maximumAge: 5000, timeout: 20000 }
    );
  }

  gpsRefreshBtn?.addEventListener("click", requestGeolocation);

  // ---------- Stream ----------

  img.addEventListener("error", () => {
    if (img.src) {
      notify("No se pudo abrir el stream. Probá con otro índice de cámara.", "error");
      startBtn.disabled = false;
      stopBtn.disabled = true;
      snapshotBtn.disabled = true;
    }
  });

  startBtn.addEventListener("click", () => {
    const params = new URLSearchParams({
      device: deviceInput.value,
      confidence: confInput.value,
      t: Date.now(),
    });
    img.src = `/camara/vivo/stream?${params}`;
    startBtn.disabled = true;
    stopBtn.disabled = false;
    snapshotBtn.disabled = false;
    notify("Conectando · solicitando GPS…");
    // Pido geolocalización al arrancar el stream (mismo momento en el que el
    // usuario está aceptando permisos de cámara del servidor, así se junta).
    requestGeolocation();
  });

  stopBtn.addEventListener("click", () => {
    img.src = "";
    startBtn.disabled = false;
    stopBtn.disabled = true;
    snapshotBtn.disabled = true;
    notify("Stream detenido", "ok");
  });

  // ---------- Snapshot (con GPS) ----------

  snapshotBtn?.addEventListener("click", async () => {
    if (currentLat === null || currentLon === null) {
      notify("Todavía no hay GPS. Esperá o refrescá.", "warning");
      return;
    }

    snapshotBtn.disabled = true;
    notify("Capturando frame…");

    const form = new FormData();
    form.append("confidence", confInput.value);
    form.append("device", deviceInput.value);
    form.append("manual_lat", currentLat);
    form.append("manual_lon", currentLon);

    try {
      const res = await fetch("/camara/vivo/snapshot", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      rCount.textContent = data.count;
      rImage.src = data.image_url + "?t=" + Date.now();
      if (data.record) {
        rSeverity.textContent = data.record.severity;
        rSeverity.className = "severity-badge sev-" + data.record.severity;
        rSeverityWrap.hidden = false;
      } else {
        rSeverityWrap.hidden = true;
      }
      resultBox.hidden = false;

      notify(
        data.record
          ? `Frame capturado · guardado en el mapa`
          : `Frame capturado · ${data.count} detecciones (sin guardar por falta de GPS)`,
        "ok"
      );
    } catch (err) {
      notify(`Error: ${err.message}`, "error");
    } finally {
      snapshotBtn.disabled = false;
    }
  });

  window.addEventListener("beforeunload", () => {
    img.src = "";
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
  });
})();

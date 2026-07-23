/*
 * Captura desde la cámara del navegador con geolocalización.
 *
 * Nuevo (vs versión anterior):
 *  - Al activar la cámara, se solicita también la Geolocation API del browser
 *  - Muestra las coordenadas en tiempo real (con precisión estimada en metros)
 *  - Envía manual_lat / manual_lon con la foto para que el backend guarde
 *    un PotholeRecord georreferenciado
 *
 * IMPORTANTE: la Geolocation API SOLO funciona en HTTPS o localhost. En dev
 * con http://127.0.0.1 sí funciona; en producción hay que servir por HTTPS.
 */
(() => {
  "use strict";

  const preview   = document.getElementById("preview");
  const canvas    = document.getElementById("canvas");
  const startBtn  = document.getElementById("start");
  const captureBtn= document.getElementById("capture");
  const status    = document.getElementById("status");
  const confInput = document.getElementById("confidence");

  const gpsStatus = document.getElementById("gps-status");   // texto de estado
  const gpsCoords = document.getElementById("gps-coords");   // coordenadas
  const gpsAcc    = document.getElementById("gps-accuracy"); // precisión ± m
  const gpsRefreshBtn = document.getElementById("gps-refresh");

  const resultBox = document.getElementById("result");
  const rCount = document.getElementById("r-count");
  const rMax   = document.getElementById("r-max");
  const rAvg   = document.getElementById("r-avg");
  const rImage = document.getElementById("r-image");
  const rSeverityWrap = document.getElementById("r-severity-wrap");
  const rSeverity = document.getElementById("r-severity");
  const rGpsWrap = document.getElementById("r-gps-wrap");
  const rGps = document.getElementById("r-gps");

  // Estado
  let stream = null;
  let watchId = null;           // ID del watchPosition
  let currentLat = null;
  let currentLon = null;
  let currentAccuracy = null;

  const notify = (msg, type) => {
    if (typeof window.toast === "function") window.toast(msg, type);
    if (status) status.textContent = msg;
  };

  // ---------- Geolocation ----------

  function setGpsUI(state, lat, lon, acc) {
    // states: "requesting", "ok", "denied", "error", "unsupported"
    if (state === "ok") {
      gpsStatus.textContent = "GPS activo";
      gpsStatus.className = "gps-badge gps-ok";
      gpsCoords.textContent = `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
      gpsAcc.textContent = `± ${Math.round(acc)} m`;
    } else if (state === "requesting") {
      gpsStatus.textContent = "Solicitando ubicación…";
      gpsStatus.className = "gps-badge gps-loading";
      gpsCoords.textContent = "—";
      gpsAcc.textContent = "";
    } else if (state === "denied") {
      gpsStatus.textContent = "Permiso denegado";
      gpsStatus.className = "gps-badge gps-error";
      gpsCoords.textContent = "Sin ubicación · el bache no se guardará en el mapa";
      gpsAcc.textContent = "";
    } else if (state === "unsupported") {
      gpsStatus.textContent = "GPS no disponible";
      gpsStatus.className = "gps-badge gps-error";
      gpsCoords.textContent = "El navegador no soporta Geolocation API";
      gpsAcc.textContent = "";
    } else {
      gpsStatus.textContent = "Error de GPS";
      gpsStatus.className = "gps-badge gps-error";
      gpsCoords.textContent = "—";
      gpsAcc.textContent = "";
    }
  }

  function requestGeolocation() {
    if (!("geolocation" in navigator)) {
      setGpsUI("unsupported");
      return;
    }
    setGpsUI("requesting");
    // watchPosition: actualización continua mientras el usuario se mueve.
    // Útil porque un operador que camina y saca fotos quiere el GPS actualizado.
    // enableHighAccuracy usa el chip GPS del celular (vs solo WiFi/celular).
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
    watchId = navigator.geolocation.watchPosition(
      (pos) => {
        currentLat = pos.coords.latitude;
        currentLon = pos.coords.longitude;
        currentAccuracy = pos.coords.accuracy;
        setGpsUI("ok", currentLat, currentLon, currentAccuracy);
      },
      (err) => {
        if (err.code === err.PERMISSION_DENIED) setGpsUI("denied");
        else setGpsUI("error");
      },
      {
        enableHighAccuracy: true,
        maximumAge: 5000,       // 5 s de cache es suficiente
        timeout: 20000,
      }
    );
  }

  gpsRefreshBtn?.addEventListener("click", requestGeolocation);

  // ---------- Cámara ----------

  startBtn.addEventListener("click", async () => {
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      stream = media;
      preview.srcObject = media;
      captureBtn.disabled = false;
      startBtn.disabled = true;
      notify("Cámara activa · solicitando GPS…", "ok");

      // Al activar la cámara, aprovecho el permiso "concedido" para pedir GPS
      requestGeolocation();
    } catch (err) {
      notify(`No se pudo activar la cámara: ${err.message}`, "error");
    }
  });

  captureBtn.addEventListener("click", async () => {
    const w = preview.videoWidth;
    const h = preview.videoHeight;
    if (!w || !h) {
      notify("La cámara aún no transmite frames.", "warning");
      return;
    }

    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(preview, 0, 0, w, h);

    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92)
    );

    const form = new FormData();
    form.append("foto", blob, "captura.jpg");
    form.append("confidence", confInput.value);
    // Adjunto las coords si las tengo (el backend valida y actúa en consecuencia)
    if (currentLat !== null && currentLon !== null) {
      form.append("manual_lat", currentLat);
      form.append("manual_lon", currentLon);
    }

    notify("Analizando…");
    captureBtn.disabled = true;

    try {
      const res = await fetch("/camara/foto", { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || `HTTP ${res.status}`);
      }
      const data = await res.json();

      rCount.textContent = data.count;
      rMax.textContent = data.max_confidence.toFixed(2);
      rAvg.textContent = data.average_confidence.toFixed(2);
      rImage.src = data.image_url + "?t=" + Date.now();

      if (data.record) {
        rSeverity.textContent = data.record.severity;
        rSeverity.className = "severity-badge sev-" + data.record.severity;
        rSeverityWrap.hidden = false;
      } else {
        rSeverityWrap.hidden = true;
      }

      if (data.location) {
        rGps.textContent = `${data.location.latitude.toFixed(6)}, ${data.location.longitude.toFixed(6)}`;
        rGpsWrap.hidden = false;
      } else {
        rGpsWrap.hidden = true;
      }

      resultBox.hidden = false;

      const savedNote = data.record ? " · guardado en el mapa" : "";
      notify(`Listo · ${data.count} detección${data.count === 1 ? "" : "es"}${savedNote}`, "ok");
    } catch (err) {
      notify(`Error al analizar: ${err.message}`, "error");
    } finally {
      captureBtn.disabled = false;
    }
  });

  window.addEventListener("beforeunload", () => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
  });
})();

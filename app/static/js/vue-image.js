/*
 * Página de imagen con Vue 3 + picker de ubicación en mapa (Leaflet).
 *
 * Flujo:
 *   1. Usuario arrastra/elige foto → preview + POST silencioso a /imagen/api/exif-gps
 *   2. Si la foto trae EXIF GPS → se pre-llena el marcador en el mapa
 *   3. Usuario puede click en cualquier punto del mapa para OVERRIDEAR el GPS
 *   4. Click "Procesar" → POST FormData con manual_lat/manual_lon a /imagen/api/process
 *   5. Backend usa manual > EXIF > ninguna
 *
 * El picker resuelve el problema real: EXIF de baja precisión que cae en
 * el lago Titicaca o dentro de casas donde no hay baches.
 */

const { createApp, ref, computed, onMounted, nextTick, watch } = Vue;

// Centro por default en el promedio Puno-Juliaca
const DEFAULT_CENTER = [-15.67, -70.08];
const DEFAULT_ZOOM = 10;

createApp({
  delimiters: ["[[", "]]"],

  setup() {
    // ---- Estado ----
    const file = ref(null);
    const filePreview = ref(null);
    const fileName = ref("");
    const fileSize = ref(0);
    const dragOver = ref(false);
    const confidence = ref(0.5);
    const augment = ref(false);
    const processing = ref(false);
    const result = ref(null);
    const error = ref(null);

    // Estado del picker
    const manualLat = ref(null);
    const manualLon = ref(null);
    const exifLat = ref(null);
    const exifLon = ref(null);
    const locationSource = ref("none");   // "manual" | "exif" | "none"

    const dropInput = ref(null);

    // Leaflet (no reactivo)
    let leafletMap = null;
    let leafletMarker = null;

    // ---- Computados ----
    const hasFile = computed(() => !!file.value);
    const canSubmit = computed(() => hasFile.value && !processing.value);
    const sizeFormatted = computed(() => formatBytes(fileSize.value));
    const hasLocation = computed(() => manualLat.value !== null && manualLon.value !== null);

    const locationLabel = computed(() => {
      if (!hasLocation.value) return "Sin ubicación seleccionada";
      const src = locationSource.value === "manual" ? "Ubicación manual" : "Ubicación del EXIF";
      return `${src}: ${manualLat.value.toFixed(6)}, ${manualLon.value.toFixed(6)}`;
    });

    // ---- Métodos ----
    function formatBytes(bytes) {
      if (!bytes) return "0 B";
      const units = ["B", "KB", "MB", "GB"];
      let i = 0, b = bytes;
      while (b >= 1024 && i < units.length - 1) { b /= 1024; i++; }
      return `${b.toFixed(2)} ${units[i]}`;
    }

    function pickFile(evt) {
      const f = evt.target.files?.[0] || evt.dataTransfer?.files?.[0];
      if (!f) return;
      if (!f.type.startsWith("image/")) {
        showToast(`"${f.name}" no es una imagen.`, "error");
        return;
      }
      file.value = f;
      fileName.value = f.name;
      fileSize.value = f.size;
      const reader = new FileReader();
      reader.onload = e => { filePreview.value = e.target.result; };
      reader.readAsDataURL(f);
      result.value = null;
      error.value = null;

      // Consultar EXIF GPS al backend para pre-poblar el mapa
      probeExifGps(f);
    }

    function onDrop(evt) {
      evt.preventDefault();
      dragOver.value = false;
      pickFile(evt);
    }
    function onDragOver(evt) { evt.preventDefault(); dragOver.value = true; }
    function onDragLeave() { dragOver.value = false; }

    function reset() {
      file.value = null;
      filePreview.value = null;
      fileName.value = "";
      fileSize.value = 0;
      result.value = null;
      error.value = null;
      manualLat.value = null;
      manualLon.value = null;
      exifLat.value = null;
      exifLon.value = null;
      locationSource.value = "none";
      if (dropInput.value) dropInput.value.value = "";
      removeMarker();
      recenterMap(DEFAULT_CENTER, DEFAULT_ZOOM);
    }

    async function probeExifGps(f) {
      const form = new FormData();
      form.append("imagen", f);
      try {
        const res = await fetch("/imagen/api/exif-gps", { method: "POST", body: form });
        const data = await res.json();
        if (data.location) {
          exifLat.value = data.location.latitude;
          exifLon.value = data.location.longitude;
          // Pre-llenar el picker con el EXIF (el usuario puede corregir haciendo click)
          setLocation(exifLat.value, exifLon.value, "exif");
          showToast("GPS detectado en EXIF · podés corregirlo en el mapa", "ok");
        } else {
          showToast("Sin GPS en EXIF · elegí un punto en el mapa", "warning");
        }
      } catch (err) {
        // silencioso: el EXIF probe es una comodidad, no un bloqueante
      }
    }

    function setLocation(lat, lon, source) {
      manualLat.value = lat;
      manualLon.value = lon;
      locationSource.value = source;
      placeMarker(lat, lon);
      if (leafletMap) {
        leafletMap.setView([lat, lon], Math.max(leafletMap.getZoom(), 13));
      }
    }

    function useExifLocation() {
      if (exifLat.value !== null && exifLon.value !== null) {
        setLocation(exifLat.value, exifLon.value, "exif");
      }
    }

    function clearLocation() {
      manualLat.value = null;
      manualLon.value = null;
      locationSource.value = "none";
      removeMarker();
    }

    // ---- Leaflet: init + marker + click ----
    function initMap() {
      const el = document.getElementById("location-picker-map");
      if (!el || leafletMap) return;

      leafletMap = L.map(el, {
        center: DEFAULT_CENTER,
        zoom: DEFAULT_ZOOM,
        scrollWheelZoom: false,      // evita robar el scroll de la página
      });

      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: '© OpenStreetMap',
        maxZoom: 19,
      }).addTo(leafletMap);

      // Click en el mapa = marker + coords manuales (overridea el EXIF si lo había)
      leafletMap.on("click", (e) => {
        setLocation(e.latlng.lat, e.latlng.lng, "manual");
      });

      // Botón para habilitar el scroll (patrón común en pickers embebidos)
      leafletMap.on("focus",  () => leafletMap.scrollWheelZoom.enable());
      leafletMap.on("blur",   () => leafletMap.scrollWheelZoom.disable());
    }

    function placeMarker(lat, lon) {
      if (!leafletMap) return;
      if (leafletMarker) {
        leafletMarker.setLatLng([lat, lon]);
      } else {
        leafletMarker = L.marker([lat, lon], { draggable: true }).addTo(leafletMap);
        leafletMarker.on("dragend", (e) => {
          const p = e.target.getLatLng();
          manualLat.value = p.lat;
          manualLon.value = p.lng;
          locationSource.value = "manual";
        });
      }
    }

    function removeMarker() {
      if (leafletMarker && leafletMap) {
        leafletMap.removeLayer(leafletMarker);
        leafletMarker = null;
      }
    }

    function recenterMap(center, zoom) {
      if (leafletMap) leafletMap.setView(center, zoom);
    }

    // ---- Submit final ----
    async function submit() {
      if (!canSubmit.value) return;
      processing.value = true;
      error.value = null;
      result.value = null;

      const form = new FormData();
      form.append("imagen", file.value);
      form.append("confidence", confidence.value);
      form.append("augment", augment.value ? "true" : "false");
      // Sólo enviar coords si el usuario eligió/aceptó una — el backend
      // resuelve manual > EXIF > ninguna si estos campos no vienen.
      if (hasLocation.value) {
        form.append("manual_lat", manualLat.value);
        form.append("manual_lon", manualLon.value);
      }

      try {
        const res = await fetch("/imagen/api/process", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        result.value = data;
        setTimeout(() => {
          document.querySelector(".vue-result")?.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 100);
        showToast("Imagen procesada correctamente", "ok");
      } catch (err) {
        error.value = err.message;
        showToast(`Error: ${err.message}`, "error");
      } finally {
        processing.value = false;
      }
    }

    // ---- Toast local ----
    function showToast(msg, type) {
      let cont = document.querySelector(".toast-container");
      if (!cont) {
        cont = document.createElement("div");
        cont.className = "toast-container";
        document.body.appendChild(cont);
      }
      const el = document.createElement("div");
      el.className = "toast" + (type ? ` toast-${type}` : "");
      el.textContent = msg;
      cont.appendChild(el);
      setTimeout(() => {
        el.classList.add("dismissing");
        el.addEventListener("animationend", () => el.remove(), { once: true });
      }, 3500);
    }

    // ---- Helpers de formato ----
    function fmtPct(v) { return v == null ? "—" : (v * 100).toFixed(0) + "%"; }
    function fmtCoord(loc) {
      if (!loc) return null;
      return `${loc.latitude.toFixed(6)}, ${loc.longitude.toFixed(6)}`;
    }

    // ---- Lifecycle ----
    onMounted(() => {
      // Espero un tick para que Leaflet mida el contenedor correcto
      nextTick(() => initMap());
    });

    return {
      // estado
      file, filePreview, fileName, fileSize, sizeFormatted,
      dragOver, confidence, augment, processing, result, error,
      dropInput,
      manualLat, manualLon, exifLat, exifLon, locationSource,
      // computados
      hasFile, canSubmit, hasLocation, locationLabel,
      // métodos
      pickFile, onDrop, onDragOver, onDragLeave, reset, submit,
      setLocation, useExifLocation, clearLocation,
      // helpers
      fmtPct, fmtCoord,
    };
  },
}).mount("#image-app");

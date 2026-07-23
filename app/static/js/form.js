/*
 * Interactividad de los formularios.
 * - Drag & drop para subir imágenes con preview en miniatura.
 * - Slider de confianza con valor en vivo.
 * - Bloqueo del botón al enviar para evitar doble click en tareas largas.
 * - Toasts flotantes para errores que no requieren recarga.
 * - Animación de los números en el bloque de resultados.
 * - Menú hamburguesa en móvil.
 *
 * Todo está envuelto en un IIFE (función auto-invocada) para no contaminar
 * el scope global con variables sueltas.
 */
(() => {
  "use strict";

  // ----------------------------------------------------------------
  // Utilidades
  // ----------------------------------------------------------------

  // Formatea bytes a algo legible: 12345 -> "12.06 KB"
  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let i = 0;
    while (bytes >= 1024 && i < units.length - 1) {
      bytes /= 1024;
      i++;
    }
    return `${bytes.toFixed(2)} ${units[i]}`;
  }

  // ----------------------------------------------------------------
  // Toast (notificaciones)
  // ----------------------------------------------------------------

  // Reutilizo UN solo contenedor de toasts para toda la página. Si no existe
  // lo creo la primera vez que se necesite.
  function getToastContainer() {
    let cont = document.querySelector(".toast-container");
    if (!cont) {
      cont = document.createElement("div");
      cont.className = "toast-container";
      document.body.appendChild(cont);
    }
    return cont;
  }

  // Muestra un toast del tipo indicado durante `duration` ms.
  // Tipos: "error" (default), "ok", "warning". Lo expongo en window para que
  // otros scripts (live.js, camera.js) lo puedan usar también.
  function toast(message, type, duration) {
    duration = duration || 3500;
    const cont = getToastContainer();
    const el = document.createElement("div");
    el.className = "toast" + (type ? ` toast-${type}` : "");
    el.textContent = message;
    cont.appendChild(el);

    // Después de `duration` ms le agrego la clase "dismissing" que dispara la
    // animación de salida, y al terminar la animación lo saco del DOM.
    setTimeout(() => {
      el.classList.add("dismissing");
      el.addEventListener("animationend", () => el.remove(), { once: true });
    }, duration);
  }
  window.toast = toast;

  // ----------------------------------------------------------------
  // Dropzone (subida de imagen con drag & drop)
  // ----------------------------------------------------------------

  document.querySelectorAll(".dropzone").forEach((zone) => {
    const input = zone.querySelector('input[type="file"]');
    if (!input) return;

    // Tres eventos cubren las interacciones de arrastre: cuando el archivo
    // entra al área, cuando sale, y cuando se suelta encima.
    ["dragenter", "dragover"].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        // preventDefault evita que el navegador abra el archivo en una pestaña.
        e.preventDefault();
        e.stopPropagation();
        zone.classList.add("hover");
      });
    });

    ["dragleave", "drop"].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        zone.classList.remove("hover");
      });
    });

    // Cuando se suelta un archivo, lo asigno al input "real" para que vaya
    // junto con el form al hacer submit. El truco: input.files es de solo
    // lectura, pero se puede asignar un DataTransfer.files.
    zone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || !files.length) return;
      input.files = files;
      showPreview(zone, files[0]);
    });

    // También actualizo la preview si el usuario eligió por click clásico.
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) {
        showPreview(zone, input.files[0]);
      }
    });
  });

  // Muestra la miniatura del archivo seleccionado dentro de la dropzone.
  function showPreview(zone, file) {
    if (!file.type.startsWith("image/")) {
      toast(`"${file.name}" no es una imagen.`, "error");
      return;
    }

    // FileReader lee el archivo como Data URL para mostrarlo sin subirlo aún.
    // Es asíncrono: cuando termina, dispara onload con el resultado en base64.
    const reader = new FileReader();
    reader.onload = (e) => {
      zone.classList.add("has-file");
      zone.innerHTML = `
        <div class="dropzone-preview">
          <img src="${e.target.result}" alt="Vista previa">
          <div class="file-meta">
            <strong>${file.name}</strong>
            <span>${formatBytes(file.size)} · clic en "Procesar" para enviar</span>
          </div>
        </div>
      `;
      // Re-añado el input al DOM porque innerHTML lo borró.
      // Sin esto, el form no tendría el archivo al hacer submit.
      const form = zone.closest("form");
      if (form) {
        const fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.name = "imagen";
        fileInput.accept = "image/*";
        // Reutilizo el File ya leído usando DataTransfer.
        const dt = new DataTransfer();
        dt.items.add(file);
        fileInput.files = dt.files;
        zone.appendChild(fileInput);
      }
    };
    reader.readAsDataURL(file);
  }

  // ----------------------------------------------------------------
  // Slider de confianza con valor en vivo
  // ----------------------------------------------------------------

  document.querySelectorAll('input[type="range"].slider').forEach((slider) => {
    // El label que muestra el valor vive en un elemento con data-bind apuntando
    // al id del slider. Así puedo tener varios sliders en una misma página
    // sin que se pisen entre sí.
    const labelId = slider.dataset.value;
    const label = labelId ? document.getElementById(labelId) : null;
    if (!label) return;

    const sync = () => {
      // toFixed(2) limita a 2 decimales para que no se vea "0.30000000004".
      label.textContent = parseFloat(slider.value).toFixed(2);
    };

    // input dispara mientras se arrastra; change al soltar. Uso input para
    // que la actualización sea inmediata y se sienta fluido.
    slider.addEventListener("input", sync);
    sync();   // inicializo el label con el valor actual al cargar la página
  });

  // ----------------------------------------------------------------
  // Bloqueo del submit + feedback visual
  // ----------------------------------------------------------------

  document.querySelectorAll("form.form").forEach((form) => {
    form.addEventListener("submit", (e) => {
      // Antes de bloquear el botón valido que haya archivo si el form lo
      // requiere. Si no, el usuario verá "Procesando..." sin que pase nada.
      const fileInput = form.querySelector('input[type="file"]');
      if (fileInput && fileInput.required && !fileInput.files.length) {
        e.preventDefault();
        toast("Selecciona o arrastra una imagen antes de procesar.", "warning");
        return;
      }

      const btn = form.querySelector("button[type=submit]");
      if (!btn) return;
      btn.disabled = true;
      btn.dataset.original = btn.textContent;
      // Pongo el texto y un spinner CSS pequeño (puntos animados con texto).
      btn.textContent = "Procesando…";
    });
  });

  // ----------------------------------------------------------------
  // Animación de números en el bloque de resultados
  // ----------------------------------------------------------------

  // Busca todos los <dd> con data-animate y los anima desde 0 hasta su valor.
  // Para confianzas (0.85, etc.) preserva los decimales; para enteros queda
  // como entero.
  document.querySelectorAll("[data-animate]").forEach((el) => {
    const target = parseFloat(el.dataset.animate);
    if (Number.isNaN(target)) return;

    const decimals = (el.dataset.animate.split(".")[1] || "").length;
    const duration = 700;   // ms
    const start = performance.now();

    const step = (now) => {
      const progress = Math.min((now - start) / duration, 1);
      // Curva ease-out: arranca rápido y desacelera. Se siente menos robótico
      // que una rampa lineal.
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = target * eased;
      el.textContent = decimals ? current.toFixed(decimals) : Math.round(current);
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });

  // ----------------------------------------------------------------
  // Menú hamburguesa en móvil
  // ----------------------------------------------------------------

  const toggle = document.querySelector(".nav-toggle");
  const nav = document.querySelector(".nav");
  if (toggle && nav) {
    toggle.addEventListener("click", () => {
      nav.classList.toggle("open");
      // Cambio el ícono de barras a cruz cuando está abierto
      toggle.textContent = nav.classList.contains("open") ? "✕" : "≡";
      toggle.setAttribute(
        "aria-expanded",
        nav.classList.contains("open") ? "true" : "false"
      );
    });
  }

  // ----------------------------------------------------------------
  // Scroll automático al resultado tras procesar
  // ----------------------------------------------------------------

  // Cuando el servidor renderiza un .result VISIBLE, lo más probable es que
  // el usuario quiera verlo. Hago scroll suave hacia él al cargar la página.
  // El check de offsetParent descarta elementos ocultos (hidden, display:none),
  // así no se dispara en la página de cámara donde el resultado vive oculto
  // hasta que JS lo muestra al capturar.
  const resultBlock = document.querySelector(".result");
  if (resultBlock && resultBlock.offsetParent !== null) {
    setTimeout(() => {
      resultBlock.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);
  }
})();

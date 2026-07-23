/*
 * Efectos JS globales:
 *   1) Scroll reveal — elementos con [data-reveal] fade+slide al entrar en viewport
 *   2) Ripple effect en botones .btn al click (estilo Material/Bootstrap 5.3)
 *   3) Smooth scroll para anchor links dentro de la página
 *
 * Sin dependencias externas — usa IntersectionObserver (soportado en todo
 * navegador moderno). Se carga en el layout base para que funcione en todas
 * las páginas sin tener que declararlo por template.
 */
(() => {
  "use strict";

  // ==========================================================
  // 1) Scroll reveal con IntersectionObserver
  // ==========================================================

  // Selecciono todos los elementos marcados con data-reveal.
  // Los observo con IntersectionObserver: cuando entran al viewport,
  // les agrego .revealed que dispara la transición CSS.
  function setupScrollReveal() {
    const items = document.querySelectorAll("[data-reveal]");
    if (!items.length || !("IntersectionObserver" in window)) return;

    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("revealed");
          io.unobserve(entry.target);   // una sola vez, no reactiva al salir
        }
      });
    }, {
      threshold: 0.1,          // dispara cuando 10% del elemento es visible
      rootMargin: "0px 0px -50px 0px",  // pequeño offset para "adelantar" el trigger
    });

    items.forEach((el) => io.observe(el));
  }

  // ==========================================================
  // 2) Ripple effect en botones
  // ==========================================================

  // Efecto onda al hacer click en cualquier .btn (estilo Material/BS 5.3).
  // Crea un span circular en la posición del click, animado por CSS.
  function setupRipple() {
    document.addEventListener("click", (e) => {
      const btn = e.target.closest(".btn");
      if (!btn || btn.disabled) return;

      const rect = btn.getBoundingClientRect();
      const size = Math.max(rect.width, rect.height);
      const x = e.clientX - rect.left - size / 2;
      const y = e.clientY - rect.top - size / 2;

      const ripple = document.createElement("span");
      ripple.className = "ripple";
      Object.assign(ripple.style, {
        width: size + "px",
        height: size + "px",
        left: x + "px",
        top: y + "px",
      });
      btn.appendChild(ripple);

      // Cleanup después de la animación (600ms según CSS)
      ripple.addEventListener("animationend", () => ripple.remove());
    });
  }

  // ==========================================================
  // 3) Smooth scroll para anchor links
  // ==========================================================

  function setupSmoothScroll() {
    document.querySelectorAll('a[href^="#"]').forEach((link) => {
      link.addEventListener("click", (e) => {
        const target = document.querySelector(link.getAttribute("href"));
        if (!target) return;
        e.preventDefault();
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }

  // ==========================================================
  // Bootstrap-style: toggle de nav en móvil
  // (movido acá desde form.js para centralizar los "effects")
  // ==========================================================

  function setupNavToggle() {
    const toggle = document.querySelector(".nav-toggle");
    const nav = document.querySelector(".nav");
    if (!toggle || !nav) return;
    toggle.addEventListener("click", () => {
      nav.classList.toggle("open");
      toggle.textContent = nav.classList.contains("open") ? "✕" : "≡";
      toggle.setAttribute(
        "aria-expanded",
        nav.classList.contains("open") ? "true" : "false",
      );
    });
  }

  // ==========================================================
  // Init
  // ==========================================================

  // DOMContentLoaded para que el DOM esté listo antes de conectar los efectos.
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  function init() {
    setupScrollReveal();
    setupRipple();
    setupSmoothScroll();
    setupNavToggle();
  }
})();

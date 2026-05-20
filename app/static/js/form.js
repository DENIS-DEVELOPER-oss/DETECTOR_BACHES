(() => {
  // Bloquea el botón de submit y cambia su texto para evitar envíos duplicados
  // de tareas largas (procesar imagen/video).
  document.querySelectorAll("form.form").forEach((form) => {
    form.addEventListener("submit", () => {
      const btn = form.querySelector("button[type=submit]");
      if (!btn) return;
      btn.disabled = true;
      btn.dataset.original = btn.textContent;
      btn.textContent = "Procesando...";
    });
  });
})();

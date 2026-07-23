/*
 * Home enhancements con Vue 3.
 * Solo agrega:
 *  - Contadores KPI del hero con animación easing (cuentan desde 0 al valor)
 *  - Cards de modo aparecen con stagger (una cada 80 ms)
 *
 * Los datos vienen del atributo data-target del HTML (populado por Jinja),
 * así el server-render sigue funcionando si JS falla.
 */

const { createApp, ref, onMounted, nextTick } = Vue;

createApp({
  delimiters: ["[[", "]]"],

  setup() {
    const totalPotholes = ref(0);
    const targetPotholes = ref(0);
    const modelName = ref("");
    const device = ref("");
    const cardsVisible = ref(false);

    // Anima un ref desde 0 hasta target con easing cubic-out.
    function animate(target, duration = 900) {
      const startTime = performance.now();
      function step(now) {
        const t = Math.min((now - startTime) / duration, 1);
        const eased = 1 - Math.pow(1 - t, 3);
        totalPotholes.value = Math.round(target * eased);
        if (t < 1) requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    }

    onMounted(async () => {
      // Leo los data-* del root Jinja renderizó
      const root = document.getElementById("home-app");
      targetPotholes.value = parseInt(root.dataset.total || "0", 10);
      modelName.value = root.dataset.modelName || "";
      device.value = root.dataset.device || "";

      // Pequeño delay para que la transición inicial se note
      await nextTick();
      animate(targetPotholes.value);
      setTimeout(() => { cardsVisible.value = true; }, 200);
    });

    return { totalPotholes, targetPotholes, modelName, device, cardsVisible };
  },
}).mount("#home-app");
